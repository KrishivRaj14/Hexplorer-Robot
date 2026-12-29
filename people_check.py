#!/usr/bin/env python3
"""people_check.py - find PEOPLE with the LiDAR and the camera (for "dance when
it sees someone"). The robot does NOT move. Run it with the sensors on:

  bash ~/robot_start.sh --people        (starts the sensors if needed, then this)

Every LiDAR frame (the last ~0.5 s of points, straightened with the IMU):
  1. heights above the floor (floor plane found in the points)
  2. points 0.1-2.3 m above the floor, 0.4-8 m away, not the robot itself
  3. grouped into blobs (10 cm floor squares that touch)
  4. a blob is a PERSON CANDIDATE if it is shaped like a standing person:
       * 0.15-0.8 m wide, at most 0.9 m long (seen from above)
       * top 1.3-2.2 m above the floor
       * a column: points at most heights from 0.3 m up to its top
       * a body at chest height (0.9-1.4 m): at least 0.2 m wide (not a pole)
       * on its own: no other blob within 0.3 m (not part of a wall/shelf)
     No movement needed - someone standing still counts too.
  This is done in three layers: everything, above 0.55 m, and above ~1 m, so a
  rug, couch, table or plant touching the person does not hide them.
  Close up the LiDAR cannot see all of a person: it looks up 52 deg but is
  tilted ~12 deg forward, so ahead only ~40 deg (at 1 m: up to the waist, at
  0.5 m: the knees). There it accepts, up to the height it can see:
       * a body going on out of view ("close, head not visible"), or
       * two legs: two columns 5-30 cm wide, 0.12-0.55 m apart ("two legs")
       * someone it recognised further away who walked closer ("followed")

The CAMERA then checks (person_cam.py, a small neural network, ~5 pictures/s):
  PERSON        green   the camera recognises a human there (3 of the last 5
                        pictures) and the LiDAR gives the distance
  person?       blue    person-shaped for the LiDAR, but the camera does not look
                        there (it sees 27 deg to each side), is not sure yet, or
                        it is too dark
  not a person  orange  the camera looks right at it and sees no human, or
                        the shape is wrong
All around the robot, up to 4 m away (NEAR).
Someone the camera is sure about counts even if the LiDAR shape failed (next to
a wall, sitting, only legs).

Output: a line per candidate twice a second, and a page at
http://192.168.1.10:8081 with the LiDAR from above, the camera picture (box =
what the camera recognised, line = where the LiDAR has it) and the list.
"""
import json
import math
import os
import socket
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wander import (fit_floor, level_rotation, png_bytes, SELF_HALF_WIDTH, SELF_BACK,  # noqa: E402
                    LIDAR_AHEAD, ROBOT_HALF_LENGTH, ROBOT_HALF_WIDTH)
from person_cam import DARK  # noqa: E402
from greet import in_punch_area  # noqa: E402

CELL = 0.10
H_LO, H_HI = 0.10, 2.50          # heights kept (above the floor)
R_MIN, R_MAX = 0.35, 8.0         # distance kept (from the LiDAR)
WIDTH_MIN, WIDTH_MAX = 0.15, 0.80
LENGTH_MAX = 0.90
TOP_MIN, TOP_MAX = 1.30, 2.20
ALONE = 0.30                     # nothing else this close (m)
UP_DEG = 52.0                    # the Mid-360 looks up to 52 deg
CAM_FX = 610.0                   # COLOUR camera focal length (px) at 640 wide (the depth one is wider)
CAM_SIDE = 27.0                  # the colour camera sees this far to each side (deg)
CAM_AHEAD = 0.05                 # roughly how far the camera is ahead of the LiDAR (m)
NEAR = 4.0                       # people this close count, all around the robot (m)
CAM_MIN = 0.45                   # how sure the camera has to be


def blobs(cells):
    """cells: dict (i, j) -> list of point indices. Groups touching squares
    (8 neighbours). Returns a list of lists of (i, j)."""
    seen, out = set(), []
    for c in cells:
        if c in seen:
            continue
        stack, grp = [c], []
        seen.add(c)
        while stack:
            i, j = stack.pop()
            grp.append((i, j))
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    n = (i + di, j + dj)
                    if n in cells and n not in seen:
                        seen.add(n)
                        stack.append(n)
        out.append(grp)
    return out


def view_limit(R):
    """How far up (deg from level) the tilted LiDAR sees, for every 5 deg of
    direction: the tilt lowers it ahead and raises it behind."""
    az = np.radians(np.arange(-180, 180, 5))
    el = np.radians(np.arange(85, -10, -1))
    A, E = np.meshgrid(az, el, indexing="ij")
    v = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
    seen = np.degrees(np.arcsin(np.clip((v @ R)[..., 2], -1, 1))) <= UP_DEG
    return np.degrees(el)[np.argmax(seen, axis=1)]


def to_here(xy, a, b):
    """Points seen from pose a, as seen from pose b (x, y, yaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    wx, wy = a[0] + c * xy[:, 0] - s * xy[:, 1] - b[0], a[1] + s * xy[:, 0] + c * xy[:, 1] - b[1]
    c, s = math.cos(b[2]), math.sin(b[2])
    return np.c_[c * wx + s * wy, -s * wx + c * wy]


class Follow:
    """Keeps a recognised person while they come so close that only legs show."""

    def __init__(self):
        self.who = []                         # [x, y, last seen, last recognised by shape]

    def update(self, p, cands, now):
        for c in cands:
            near = [q for q in self.who if math.hypot(q[0] - c["x"], q[1] - c["y"]) < 0.8]
            if near:
                near[0][:] = [c["x"], c["y"], now, now]
            elif c["why"].startswith("person-shaped"):
                self.who.append([c["x"], c["y"], now, now])
        for q in self.who:
            if q[3] == now or math.hypot(q[0], q[1]) > 1.8:
                continue
            k = (np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) < 0.45) & (p[:, 2] > 0.2) & (p[:, 2] < H_HI)
            k &= ~((np.abs(p[:, 1]) < SELF_HALF_WIDTH + 0.05) & (p[:, 0] > -SELF_BACK - 0.4) & (p[:, 0] < 0.25))
            if k.sum() >= 15:
                q[0], q[1] = float(p[k, 0].mean()), float(p[k, 1].mean())
                q[2] = now
                cands.append(dict(x=q[0], y=q[1], dist=math.hypot(q[0], q[1]),
                                  bearing=math.degrees(math.atan2(q[1], q[0])), width=0.0, length=0.0,
                                  top=float(np.percentile(p[k, 2], 97)), why="followed: recognised further away"))
        self.who = [q for q in self.who if now - q[2] < 1.5 and now - q[3] < 30.0]
        return cands


def detect_people(p, lidar_h, up=None, h_lo=H_LO, alone=ALONE, cell=CELL):
    """p: (N, 3) LEVEL points in the LiDAR frame (x ahead, y left), z = height
    ABOVE THE FLOOR. lidar_h: LiDAR height above the floor. up: view_limit().
    h_lo: only look at points above this height; alone: free space needed around.
    Returns (candidates, rejected): dicts with x, y, dist, bearing (deg, +left),
    width, length, top, why."""
    r = np.hypot(p[:, 0], p[:, 1])
    own = (np.abs(p[:, 1]) < SELF_HALF_WIDTH + 0.05) & (p[:, 0] < 0.25) & (
        (p[:, 0] > -SELF_BACK) | ((p[:, 0] > -SELF_BACK - 0.4) & (p[:, 2] < 0.6)))      # itself; the cable (low)
    k = (p[:, 2] > h_lo) & (p[:, 2] < H_HI) & (r > R_MIN) & (r < R_MAX) & ~own
    q = p[k]
    if not len(q):
        return [], []
    ij = np.floor(q[:, :2] / cell).astype(np.int64)
    cells = {}
    for n, (i, j) in enumerate(map(tuple, ij)):
        cells.setdefault((i, j), []).append(n)
    cells = {c: v for c, v in cells.items() if len(v) >= 2}      # ignore single stray points
    groups = blobs(cells)
    owner = {}
    for g, grp in enumerate(groups):
        for c in grp:
            owner[c] = g
    reach = int(round(alone / cell))
    cands, rej, legs = [], [], []
    for g, grp in enumerate(groups):
        idx = np.concatenate([cells[c] for c in grp])
        pts = q[idx]
        cxy = (np.array(grp, dtype=np.float64) + 0.5) * cell
        # size seen from above: along / across its main direction
        ctr = cxy.mean(axis=0)
        if len(cxy) >= 3:
            ev, evec = np.linalg.eigh(np.cov((cxy - ctr).T))
            ax = evec[:, 1]
        else:
            ax = np.array([1.0, 0.0])
        along = (cxy - ctr) @ ax
        across = (cxy - ctr) @ np.array([-ax[1], ax[0]])
        length = float(np.ptp(along)) + cell
        width = float(np.ptp(across)) + cell
        dist = float(np.hypot(*ctr))
        info = dict(x=float(ctr[0]), y=float(ctr[1]), dist=dist,
                    bearing=float(math.degrees(math.atan2(ctr[1], ctr[0]))),
                    width=width, length=length, top=float(np.percentile(pts[:, 2], 97)), why="")
        updeg = UP_DEG if up is None else float(up[int((info["bearing"] + 180) // 5) % 72])
        see_up_to = lidar_h + (dist - 0.10) * math.tan(math.radians(min(updeg, 80)))
        # close up: could this be one leg? (a thin column going on out of view)
        if h_lo == H_LO and see_up_to < 1.15 and dist < 1.6:
            real = max(np.percentile(pts[:, 0], 95) - np.percentile(pts[:, 0], 5),
                       np.percentile(pts[:, 1], 95) - np.percentile(pts[:, 1], 5))
            low = pts[:, 2].min()
            if 0.05 <= real <= 0.30 and len(pts) >= 8 and info["top"] > see_up_to - 0.20 and low < see_up_to - 0.25:
                legs.append(info)
                continue
        if length > 2.0 or len(grp) * cell * cell > 1.5:
            continue                                     # walls, shelves: not worth listing
        if width > WIDTH_MAX + 0.05 or length > LENGTH_MAX + 0.05:
            info["why"] = f"too big ({width:.2f} x {length:.2f} m)"
            rej.append(info)
            continue
        if max(width, length) < WIDTH_MIN:
            continue                                     # a thin pole / chair leg: not listed
        # can it see this high there? (close up the head is above its view)
        head_seen = see_up_to > TOP_MIN + 0.15
        top = info["top"]
        if head_seen and not (TOP_MIN <= top <= TOP_MAX):
            info["why"] = f"top {top:.2f} m (person: {TOP_MIN}-{TOP_MAX})"
            rej.append(info)
            continue
        if not head_seen and top < min(see_up_to, TOP_MIN) - 0.10:      # (a person goes on out of view)
            info["why"] = f"ends at {top:.2f} m, a person would go on"
            rej.append(info)
            continue
        # a column: points in most 0.2 m height slices from 0.3 m to its top
        hi = min(top, see_up_to)
        if h_lo > H_LO and hi < h_lo + 0.35:
            continue                                     # sees too little of it above this height
        edges = np.arange(max(0.3, h_lo + 0.05), max(hi - 0.1, 0.5), 0.2)
        if len(edges) >= 2:
            hit = np.histogram(pts[:, 2], bins=np.r_[edges, hi])[0] > 0
            fill = float(hit.mean())
        else:
            fill = 1.0
        if fill < 0.6:
            info["why"] = f"not a column (points at {fill * 100:.0f}% of heights)"
            rej.append(info)
            continue
        # a body at chest height (0.9-1.4 m): at least 0.2 m wide - a coat
        # stand or a lamp is only a thin pole there
        chest = pts[(pts[:, 2] > 0.9) & (pts[:, 2] < min(1.4, hi))]
        if hi > 1.1 and len(chest) >= 3:
            cw = float(np.ptp(np.percentile((chest[:, :2] - ctr) @ np.array([-ax[1], ax[0]]), [3, 97])))
            cl = float(np.ptp(np.percentile((chest[:, :2] - ctr) @ ax, [3, 97])))
            if max(cw, cl) < 0.18:
                info["why"] = f"only {max(cw, cl):.2f} m wide at chest height (a pole?)"
                rej.append(info)
                continue
        elif hi > 1.1:
            info["why"] = "nothing at chest height"
            rej.append(info)
            continue
        # a piece of wall, door frame or curtain: flat like a board
        if len(pts) >= 10:
            xy = pts[:, :2] - pts[:, :2].mean(axis=0)
            thick = float(np.sqrt(max(np.linalg.eigvalsh(np.cov(xy.T))[0], 0)))
            if thick < 0.022:
                info["why"] = "flat (a piece of wall, door frame, curtain?)"
                rej.append(info)
                continue
        # on its own: no other blob within ALONE
        mine = set(grp)
        touching = False
        for (i, j) in grp:
            for di in range(-reach, reach + 1):
                for dj in range(-reach, reach + 1):
                    o = owner.get((i + di, j + dj))
                    if o is not None and o != g and (i + di, j + dj) not in mine:
                        touching = True
                        break
                if touching:
                    break
            if touching:
                break
        if touching:
            info["why"] = f"something else within {alone:.1f} m (part of a wall/furniture?)"
            rej.append(info)
            continue
        info["why"] = "close, head not visible" if not head_seen else "person-shaped"
        cands.append(info)
    # two legs next to each other, nothing else that looks the same around them
    used = set()
    for a in range(len(legs)):
        for b in range(a + 1, len(legs)):
            gap = math.hypot(legs[a]["x"] - legs[b]["x"], legs[a]["y"] - legs[b]["y"])
            around = sum(math.hypot(q_["x"] - legs[a]["x"], q_["y"] - legs[a]["y"]) < 0.9 for q_ in legs)
            if 0.12 <= gap <= 0.55 and around == 2 and a not in used and b not in used:
                used |= {a, b}
                x, y = (legs[a]["x"] + legs[b]["x"]) / 2, (legs[a]["y"] + legs[b]["y"]) / 2
                cands.append(dict(x=x, y=y, dist=math.hypot(x, y), bearing=math.degrees(math.atan2(y, x)),
                                  width=gap + 0.12, length=0.15, top=max(legs[a]["top"], legs[b]["top"]),
                                  why="close: two legs"))
    for a in range(len(legs)):
        if a not in used:
            legs[a]["why"] = "one thin column (a leg? a pole?)"
            rej.append(legs[a])
    cands.sort(key=lambda d: d["dist"])
    rej.sort(key=lambda d: d["dist"])
    return cands, rej


def find_people(frames, lidar_h, up=None):
    """frames: the last LiDAR frames (level points, height above the floor).
    Looks in layers: everything; above knee height (rug, low things and the
    cable drop away); above the waist (couch, chair, table, plant drop away)."""
    cands, rej = [], []
    for n, h_lo, alone, cell in ((5, H_LO, ALONE, CELL), (2, H_LO, ALONE, CELL), (5, 0.55, 0.2, CELL),
                                 (5, 0.9, 0.0, 0.06), (5, 1.05, 0.0, 0.06)):
        c, r = detect_people(np.vstack(frames[-n:]), lidar_h, up, h_lo, alone, cell)
        for q in c:
            if h_lo > H_LO:
                q["why"] += f" (looking above {h_lo:.2f} m)"
            if not any(math.hypot(q["x"] - o["x"], q["y"] - o["y"]) < 0.45 for o in cands):
                cands.append(q)
        if n == 5 and h_lo == H_LO:
            rej = r
    rej = [q for q in rej if not any(math.hypot(q["x"] - o["x"], q["y"] - o["y"]) < 0.45 for o in cands)]
    return sorted(cands, key=lambda d: d["dist"]), rej


# ---------------------------------------------------------------- picture
def draw(p, sure, maybe, no, size=480, span=6.0):
    """Top-down picture, robot in the middle facing up, span m to each side."""
    img = np.full((size, size, 3), 250, dtype=np.uint8)
    s = size / (2 * span)

    def px(x, y):                    # LiDAR frame -> pixel (x ahead = up, y left = left)
        return (size / 2 - y * s), (size / 2 - x * s)
    for m in range(1, int(span) + 1):        # 1 m rings
        t = np.linspace(0, 2 * np.pi, 400)
        u, v = px(m * np.cos(t), m * np.sin(t))
        ok = (u >= 0) & (u < size) & (v >= 0) & (v < size)
        img[v[ok].astype(int), u[ok].astype(int)] = (215, 215, 215)
    if len(p):
        k = (p[:, 2] > H_LO) & (p[:, 2] < H_HI)
        u, v = px(p[k, 0], p[k, 1])
        ok = (u >= 0) & (u < size) & (v >= 0) & (v < size)
        img[v[ok].astype(int), u[ok].astype(int)] = (150, 150, 150)
    t = np.linspace(0, 2 * np.pi, 1500)      # people inside this circle count
    u, v = px(NEAR * np.cos(t), NEAR * np.sin(t))
    img[v.astype(int), u.astype(int)] = img[v.astype(int), u.astype(int) - 1] = (90, 150, 240)
    for sg in (1, -1):                       # where the camera looks
        t = np.linspace(0.3, NEAR, 900)
        u, v = px(CAM_AHEAD + t * math.cos(math.radians(CAM_SIDE)), sg * t * math.sin(math.radians(CAM_SIDE)))
        ok = (u >= 0) & (u < size) & (v >= 0) & (v < size)
        img[v[ok].astype(int), u[ok].astype(int)] = (90, 150, 240)
    for lst, col in ((no, (240, 150, 30)), (maybe, (40, 110, 230)), (sure, (20, 170, 60))):
        for c in lst:
            u, v = px(c["x"], c["y"])
            rr = max(4, int(0.3 * s))
            yy, xx = np.ogrid[:size, :size]
            ring = np.abs(np.hypot(xx - u, yy - v) - rr) < 2.0
            img[ring] = col
    # the robot at its real size (0.86 x 0.47 m; the LiDAR is ahead of its middle)
    u0, v0 = px(-LIDAR_AHEAD + ROBOT_HALF_LENGTH, ROBOT_HALF_WIDTH)
    u1, v1 = px(-LIDAR_AHEAD - ROBOT_HALF_LENGTH, -ROBOT_HALF_WIDTH)
    img[int(v0):int(v1) + 1, int(u0):int(u1) + 1] = (60, 100, 220)
    img[int(v0):int(v0) + 5, int(u0):int(u1) + 1] = (20, 40, 120)          # its nose
    return img


GREEN, BLUE, ORANGE = (20, 170, 60), (40, 110, 230), (240, 150, 30)


def cam_bearing(x, y):
    """Direction (deg, + = left) of a LiDAR position seen from the camera."""
    return math.degrees(math.atan2(y, max(x - CAM_AHEAD, 0.05)))


def px_to_deg(u, w):
    return math.degrees(math.atan2(w / 2.0 - u, CAM_FX * w / 640.0))


class Decide:
    """Puts LiDAR and camera together."""

    def __init__(self):
        self.seen = []                 # people: [bearing, [last 5 yes/no], x, y, last n]

    def update(self, cands, rej, boxes, n, light_ok, p):
        """boxes: camera people [(x0, y0, x1, y1, conf)] of picture n, 640 wide.
        Returns (sure, maybe, no): lists of dicts like detect_people's."""
        if boxes is None:                                    # camera check not running
            for c in cands:
                c["why"] += "; no camera check"
            return [], cands, rej
        sure, maybe, no, used = [], [], list(rej), set()
        now = []
        for b in boxes:
            if b[4] < CAM_MIN or b[3] - b[1] < 40:
                continue
            left, right, mid = px_to_deg(b[0], 640), px_to_deg(b[2], 640), px_to_deg((b[0] + b[2]) / 2, 640)
            best = None
            for k, c in enumerate(cands + rej):              # which LiDAR thing is it?
                a = cam_bearing(c["x"], c["y"])
                if c["x"] > 0.2 and right - 4 <= a <= left + 4 and k not in used:
                    sc = abs(a - mid) + (0 if k < len(cands) else 6) + 1.5 * c["dist"]
                    if best is None or sc < best[0]:
                        best = (sc, k, c)
            if best:
                used.add(best[1])
                x, y, src = best[2]["x"], best[2]["y"], best[2]
            else:                                            # no blob: nearest LiDAR points that way
                q = p[(p[:, 0] > 0.3) & (p[:, 2] > 0.25) & (p[:, 2] < 1.9)]
                a = np.degrees(np.arctan2(q[:, 1], q[:, 0] - CAM_AHEAD))
                q = q[np.abs(a - mid) < max((left - right) / 4, 1.5)]
                if len(q) < 5:
                    continue
                r = np.sort(np.hypot(q[:, 0], q[:, 1]))[len(q) // 10]
                x, y, src = r * math.cos(math.radians(mid)), r * math.sin(math.radians(mid)), None
            if math.hypot(x, y) <= NEAR:
                now.append((mid, x, y, src, b[4]))
        for mid, x, y, src, conf in now:                     # 3 of the last 5 pictures
            t = next((t for t in self.seen if abs(t[0] - mid) < 12 and t[4] != n), None) \
                or next((t for t in self.seen if abs(t[0] - mid) < 12), None)
            if t is None:
                t = [mid, [], x, y, -1]
                self.seen.append(t)
            t[0], t[2], t[3] = mid, x, y
            if t[4] != n:
                t[1], t[4] = (t[1] + [1])[-5:], n
            d = dict(src) if src else dict(width=0.0, top=0.0, length=0.0)
            d.update(x=x, y=y, dist=math.hypot(x, y), bearing=math.degrees(math.atan2(y, x)))
            if sum(t[1]) >= 3:
                shape = "" if src is None else f" + LiDAR: {src['why']}"
                d["why"] = f"camera {conf * 100:.0f}% sure{shape}"
                sure.append(d)
            else:
                d["why"] = "camera sees someone, checking again"
                maybe.append(d)
        for t in self.seen:
            if t[4] not in (n, -1):
                t[1], t[4] = (t[1] + [0])[-5:], n
        self.seen = [t for t in self.seen if sum(t[1])]
        for k, c in enumerate(cands):
            if k in used:
                continue
            a = cam_bearing(c["x"], c["y"])
            held = next((t for t in self.seen if abs(t[0] - a) < 10 and sum(t[1]) >= 3), None)
            if held:                                         # missed in this one picture only
                c["why"] = "camera saw them a moment ago"
                sure.append(c)
            elif c["x"] < 0.2 or abs(a) > CAM_SIDE - 3:
                c["why"] = "LiDAR only, the camera does not look there (" + c["why"] + ")"
                maybe.append(c)
            elif not light_ok:
                c["why"] = "too dark for the camera (" + c["why"] + ")"
                maybe.append(c)
            else:
                c["why"] = "right shape, but the camera sees no human"
                no.insert(0, c)
        no = [c for c in no if not any(math.hypot(c["x"] - q["x"], c["y"] - q["y"]) < 0.4 for q in sure + maybe)]
        return sure, maybe, no


def cam_picture(img, sure, maybe, no, boxes):
    """Half-size camera picture: box = recognised human, line = where the LiDAR has it."""
    img = img[::2, ::2].copy()
    h, w = img.shape[:2]
    for lst, col in ((no, ORANGE), (maybe, BLUE), (sure, GREEN)):
        for c in lst:
            if c["x"] > 0.3:
                u = int(round(w / 2 - CAM_FX * w / 640.0 * c["y"] / (c["x"] - CAM_AHEAD)))
                if 1 <= u < w - 1:
                    img[:, u - 1:u + 1] = col
    for b in boxes or []:
        x0, y0, x1, y1 = (int(v / 2) for v in b[:4])
        x1, y1 = min(x1, w - 1), min(y1, h - 1)
        col = GREEN if b[4] >= CAM_MIN else (180, 180, 180)
        img[y0:y0 + 3, x0:x1 + 1] = img[max(y1 - 2, 0):y1 + 1, x0:x1 + 1] = col
        img[y0:y1 + 1, x0:x0 + 3] = img[y0:y1 + 1, max(x1 - 2, 0):x1 + 1] = col
    return img


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>people check</title>
<style>body{font-family:sans-serif;margin:16px}img{border:1px solid #ccc}
td{padding:2px 10px}</style></head><body>
<h3>People check - the robot does not move</h3>
<p><b style="color:#14aa3c">green = PERSON</b> &nbsp; <b style="color:#286ee6">blue = maybe</b> &nbsp;
<b style="color:#f0961e">orange = not a person</b></p>
<div style="display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start">
<div><b>LiDAR, from above</b> (filled blue box = robot, real size, facing up; big blue circle = 4 m, people inside it count; between the two blue lines the camera checks too)<br>
<img id="p" width="480" height="480"></div>
<div><b>Camera</b> (box = human recognised, line = where the LiDAR has it)<br>
<img id="c" width="480" height="360"></div></div><div id="t"></div>
<script>
async function tick(){
  document.getElementById('p').src='pic.png?'+Date.now();
  document.getElementById('c').src='cam.png?'+Date.now();
  try{document.getElementById('t').innerHTML=await (await fetch('list.html?'+Date.now())).text();}catch(e){}
}
setInterval(tick,250);tick();
</script></body></html>"""


def serve(state, port=8081):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/pic.png"):
                body, ct = state.get("png") or png_bytes(np.full((10, 10), 255, np.uint8)), "image/png"
            elif self.path.startswith("/cam.png"):
                cam = state.get("cam")
                if cam is None:
                    body = png_bytes(np.full((240, 320), 200, np.uint8))
                else:
                    body = png_bytes(cam_picture(cam, *state.get("groups", ([], [], [])), state.get("boxes")))
                ct = "image/png"
            elif self.path.startswith("/list.html"):
                body, ct = state.get("html", "").encode(), "text/html"
            else:
                body, ct = PAGE.encode(), "text/html"
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()


def listing(sure, maybe, no, info):
    rows = [f"<p>{info}</p><table><tr><th></th><th>distance</th><th>direction</th>"
            "<th>width</th><th>top</th><th></th></tr>"]
    for lst, name, col in ((sure, "PERSON", "#128a3c"), (maybe, "person?", "#1e50c8"), (no[:8], "no", "#c06a00")):
        for c in lst:
            size = (f"<td>{c['width']:.2f} m</td><td>{c['top']:.2f} m</td>" if c["top"] else "<td>-</td><td>-</td>")
            rows.append(f"<tr style='color:{col}'><td><b>{name}</b></td><td>{c['dist']:.2f} m</td>"
                        f"<td>{c['bearing']:+.0f} deg</td>{size}<td>{c['why']}</td></tr>")
    return "".join(rows) + "</table><p>direction: + = left, - = right, 0 = straight ahead</p>"


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import PointCloud2, Imu, Image

    rclpy.init()
    node = Node("people_check")
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                     history=HistoryPolicy.KEEP_LAST, depth=2)
    rng = np.random.default_rng(1)
    imu = {"acc": None, "t": 0.0}
    follow, decide = Follow(), Decide()
    light_mode = "--light" in sys.argv        # beside explore.py: leave the processor to the walking
    from nav_msgs.msg import Odometry
    pose = {"p": None, "t": 0.0}
    out_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def on_pose(m):
        q = m.pose.pose.orientation
        pose["p"] = (m.pose.pose.position.x, m.pose.pose.position.y,
                     math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))
        pose["t"] = time.time()

    node.create_subscription(Odometry, "/lidar_odometry/pose", on_pose, qos)
    frames = []                       # last few frames (robot standing still)
    st = {"coef": None, "png": None, "html": "", "last_print": 0.0}
    threading.Thread(target=serve, args=(st,), daemon=True).start()

    def on_imu(m):
        v = np.array([m.linear_acceleration.x, m.linear_acceleration.y,
                      m.linear_acceleration.z], dtype=np.float64)
        imu["acc"] = v if imu["acc"] is None else 0.99 * imu["acc"] + 0.01 * v
        imu["t"] = time.time()

    def on_cloud(m):
        step = max(m.point_step // 4, 3)
        buf = np.frombuffer(bytes(m.data), dtype=np.float32)
        buf = buf[: (len(buf) // step) * step].reshape(-1, step)[:, :3]
        buf = buf[np.isfinite(buf).all(axis=1) & np.any(buf != 0, axis=1)]
        now = time.time()
        R = level_rotation(imu["acc"]) if (imu["acc"] is not None and now - imu["t"] < 0.5) else None
        if R is not None:
            buf = buf @ R.T.astype(np.float32)
        here = pose["p"] if now - pose["t"] < 0.6 else None
        frames.append((buf, here))
        del frames[:-5]                                     # ~0.5 s of points
        if now - st.get("looked", 0) < (0.35 if light_mode else 0.25):                # 4 times a second is plenty
            return
        st["looked"] = now
        lined = []                                          # older frames, moved to where it stands now
        for f_, at in frames:
            if here is not None and at is not None and at != here:
                f_ = f_.copy()
                f_[:, :2] = to_here(f_[:, :2], at, here)
            lined.append(f_)
        if here is not None and st.get("pose") is not None and follow.who:
            xy = to_here(np.array([q_[:2] for q_ in follow.who]), st["pose"], here)
            for q_, v_ in zip(follow.who, xy):
                q_[0], q_[1] = float(v_[0]), float(v_[1])
        st["pose"] = here
        p = np.vstack(lined)
        r = np.hypot(p[:, 0], p[:, 1])
        coef, why = fit_floor(p[(r < 3.5) & (r > 0.4)], rng)
        if coef is not None:
            st["coef"] = coef
        if st["coef"] is None:
            if now - st["last_print"] > 2:
                st["last_print"] = now
                print(f"looking for the floor... ({why})", flush=True)
            return
        a, b, c = st["coef"]
        h = p[:, 2] - (a * p[:, 0] + b * p[:, 1] + c)
        pl = np.c_[p[:, :2], h]
        cuts = np.cumsum([len(f_) for f_ in lined])[:-1]
        cands, rej = find_people(np.split(pl, cuts), -c, view_limit(R) if R is not None else None)
        cands = follow.update(pl, cands, now)
        cands, rej = [c_ for c_ in cands if c_["dist"] <= NEAR], [c_ for c_ in rej if c_["dist"] <= NEAR]
        if now - st.get("saved", 0) > 2:                     # the last picture of everything, to look into a problem
            st["saved"] = now
            q_ = np.hypot(pl[:, 0], pl[:, 1]) < 5
            try:
                np.savez_compressed("/tmp/people_last_.npz", p=pl[q_].astype(np.float32), cuts=np.cumsum(
                    [int(v.sum()) for v in np.split(q_, cuts)])[:-1], h=-c,
                    up=view_limit(R) if R is not None else np.zeros(0), cam=st.get("cam", np.zeros(0)))
                os.replace("/tmp/people_last_.npz", "/tmp/people_last.npz")
            except OSError:
                pass
        light = st.get("light")
        sure, maybe, no = decide.update(cands, rej, st.get("boxes"), st.get("cam_n", 0),
                                        light is None or light >= DARK, pl)
        if "--green" in sys.argv:                 # roam.py: only people the camera is sure of
            maybe, no = [], []
        cam = st.get("cam_state", "starting") if st.get("boxes") is None else (
            f"on, {st['cam_ms']:.0f} ms per picture, brightness {light:.0f}" + (" TOO DARK" if light < DARK else ""))
        info = (f"Camera check: {cam}. LiDAR {-c:.2f} m above the floor, {'IMU-levelled' if R is not None else 'NO IMU'}, "
                f"{len(p)} points")
        st["png"] = png_bytes(draw(pl, sure, maybe, no))
        st["groups"] = (sure, maybe, no)
        cam_ok = st.get("boxes") is not None and light >= DARK
        # room for boxing: nearest thing ahead of the nose in the punching area.
        # Close by (own front legs) only what is higher than the robot counts.
        nose = pl[:, 0] + LIDAR_AHEAD - ROBOT_HALF_LENGTH
        z_ = in_punch_area(nose, pl[:, 1]) & (pl[:, 2] > 0.2) & (pl[:, 2] < 1.9) & ((pl[:, 0] > 0.6) | (pl[:, 2] > 0.6))
        near_, far_ = np.sort(nose[z_]), np.sort(nose[z_ & (nose > 0.5)])
        front = float(near_[4]) if len(near_) > 4 else 9.0
        front_far = float(far_[11]) if len(far_) > 11 else 9.0     # beyond the reach of its own punches
        q_, n_ = np.unique(np.round(pl[z_ & (nose < 0.9), :2] / 0.05), axis=0, return_counts=True)
        fp = [[round(float(a_) * 0.05, 2), round(float(b_) * 0.05, 2)] for a_, b_ in q_[n_ >= 2][:200]]
        out_sock.sendto(json.dumps(dict(t=now, cam=cam_ok, fp=fp, front=round(front, 2), far=round(front_far, 2), people=[
            [round(float(c_["x"]), 2), round(float(c_["y"]), 2), int(any(c_ is q_ for q_ in sure))] for c_ in sure + maybe])).encode(),
            ("127.0.0.1", 45690))                               # for greet.py
        st["html"] = listing(sure, maybe, no, info)
        if now - st["last_print"] > 0.5:
            st["last_print"] = now
            say = [f"PERSON {c_['dist']:.1f} m {c_['bearing']:+.0f} deg ({c_['why']})" for c_ in sure]
            say += [f"person? {c_['dist']:.1f} m {c_['bearing']:+.0f} deg ({c_['why']})" for c_ in maybe]
            if not light_mode:
                print("  ".join(say) if say else "nobody", flush=True)

    def on_color(m):
        try:
            img = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(m.height, m.width, -1)
            img = img[:, :, :3]
            if m.encoding.lower().startswith("bgr"):
                img = img[:, :, ::-1]
            st["cam"], st["pic_n"] = np.ascontiguousarray(img), st.get("pic_n", 0) + 1
        except Exception:  # noqa  (a bad picture must not stop the check)
            pass

    def look():
        """Camera check in its own thread, always on the newest picture."""
        try:
            from person_cam import PersonCam
            net = PersonCam(threads=1 if light_mode else 2)
        except Exception as e:  # noqa  (the LiDAR part still works)
            st["cam_state"] = f"OFF ({e})"
            print(f"camera check is off: {e}", flush=True)
            return
        st["cam_state"] = "waiting for a picture"
        done = 0
        while True:
            if st.get("pic_n", 0) == done:
                time.sleep(0.02)
                continue
            done, img, t = st["pic_n"], st["cam"], time.time()
            found, light = net.find(img)
            k = 640.0 / img.shape[1]
            st["light"], st["cam_ms"] = light, 1000 * (time.time() - t)
            st["cam_n"], st["boxes"] = done, [tuple(v * k for v in b[:4]) + (b[4],) for b in found]
            time.sleep(max(0.0, (0.3 if light_mode else 0.15) - (time.time() - t)))
    threading.Thread(target=look, daemon=True).start()

    node.create_subscription(Image, "/camera/color/image_raw", on_color, qos)
    node.create_subscription(Imu, "/livox/imu", on_imu, qos)
    node.create_subscription(PointCloud2, "/livox/lidar", on_cloud, qos)
    here = (os.environ.get("SSH_CONNECTION", "").split() + [""] * 3)[2] or "192.168.1.10"      # cable or Wi-Fi
    print(f"People check: the robot does not move. Picture: http://{here}:8081  (Ctrl+C to quit)",
          flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
