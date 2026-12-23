#!/usr/bin/env python3
"""people_check.py - find PEOPLE with the LiDAR (step 1 of "dance when it sees
someone"). The robot does NOT move. Run it with the sensors on:

  bash ~/robot_start.sh --people        (starts the sensors if needed, then this)

Every LiDAR frame (the last ~0.5 s of points, straightened with the IMU):
  1. heights above the floor (floor plane found in the points)
  2. points 0.1-2.3 m above the floor, 0.4-8 m away, not the robot itself
  3. grouped into blobs (10 cm floor squares that touch)
  4. a blob is a PERSON CANDIDATE if it is shaped like a standing person:
       * 0.15-0.8 m wide, at most 0.9 m long (seen from above)
       * top 1.3-2.0 m above the floor
       * a column: points at most heights from 0.3 m up to its top
       * a body at chest height (0.9-1.4 m): at least 0.2 m wide (not a pole)
       * on its own: no other blob within 0.3 m (not part of a wall/shelf)
     No movement needed - someone standing still counts too.
  Close up the LiDAR cannot see all of a person: it looks up 52 deg but is
  tilted ~12 deg forward, so ahead only ~40 deg (at 1 m: up to the waist, at
  0.5 m: the knees). There it accepts, up to the height it can see:
       * a body going on out of view ("close, head not visible"), or
       * two legs: two columns 5-30 cm wide, 0.12-0.55 m apart ("two legs")
       * someone it recognised further away who walked closer ("followed")

Person-shaped things that are not people (coat stand, tall thin lamp) also
pass - the camera will check those later (step 2).

Output: a line per candidate twice a second, and a page at
http://192.168.1.10:8081 with: the LiDAR from above (green = person candidate,
orange = person-sized but rejected; grey = everything else), the camera
picture with a line where each of those blobs is, and the list with reasons.
"""
import math
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wander import (fit_floor, level_rotation, png_bytes, SELF_HALF_WIDTH, SELF_BACK,  # noqa: E402
                    LIDAR_AHEAD, ROBOT_HALF_LENGTH, ROBOT_HALF_WIDTH)

CELL = 0.10
H_LO, H_HI = 0.10, 2.30          # heights kept (above the floor)
R_MIN, R_MAX = 0.35, 8.0         # distance kept (from the LiDAR)
WIDTH_MIN, WIDTH_MAX = 0.15, 0.80
LENGTH_MAX = 0.90
TOP_MIN, TOP_MAX = 1.30, 2.00
ALONE = 0.30                     # nothing else this close (m)
UP_DEG = 52.0                    # the Mid-360 looks up to 52 deg
CAM_FX = 337.0 / 2               # camera focal length (px) in the half-size picture (320 wide)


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


class Follow:
    """Keeps a recognised person while they come so close that only legs show."""

    def __init__(self):
        self.who = []                         # [x, y, last seen, last recognised by shape]

    def update(self, p, cands, now):
        for c in cands:
            near = [q for q in self.who if math.hypot(q[0] - c["x"], q[1] - c["y"]) < 0.8]
            if near:
                near[0][:] = [c["x"], c["y"], now, now]
            elif c["why"] == "person-shaped":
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


def detect_people(p, lidar_h, up=None):
    """p: (N, 3) LEVEL points in the LiDAR frame (x ahead, y left), z = height
    ABOVE THE FLOOR. lidar_h: LiDAR height above the floor. up: view_limit().
    Returns (candidates, rejected): dicts with x, y, dist, bearing (deg, +left),
    width, length, top, why."""
    r = np.hypot(p[:, 0], p[:, 1])
    own = (np.abs(p[:, 1]) < SELF_HALF_WIDTH + 0.05) & (p[:, 0] > -SELF_BACK - 0.4) & (p[:, 0] < 0.25)
    k = (p[:, 2] > H_LO) & (p[:, 2] < H_HI) & (r > R_MIN) & (r < R_MAX) & ~own
    q = p[k]
    if not len(q):
        return [], []
    ij = np.floor(q[:, :2] / CELL).astype(np.int64)
    cells = {}
    for n, (i, j) in enumerate(map(tuple, ij)):
        cells.setdefault((i, j), []).append(n)
    cells = {c: v for c, v in cells.items() if len(v) >= 2}      # ignore single stray points
    groups = blobs(cells)
    owner = {}
    for g, grp in enumerate(groups):
        for c in grp:
            owner[c] = g
    reach = int(math.ceil(ALONE / CELL))
    cands, rej, legs = [], [], []
    for g, grp in enumerate(groups):
        idx = np.concatenate([cells[c] for c in grp])
        pts = q[idx]
        cxy = (np.array(grp, dtype=np.float64) + 0.5) * CELL
        # size seen from above: along / across its main direction
        ctr = cxy.mean(axis=0)
        if len(cxy) >= 3:
            ev, evec = np.linalg.eigh(np.cov((cxy - ctr).T))
            ax = evec[:, 1]
        else:
            ax = np.array([1.0, 0.0])
        along = (cxy - ctr) @ ax
        across = (cxy - ctr) @ np.array([-ax[1], ax[0]])
        length = float(np.ptp(along)) + CELL
        width = float(np.ptp(across)) + CELL
        dist = float(np.hypot(*ctr))
        info = dict(x=float(ctr[0]), y=float(ctr[1]), dist=dist,
                    bearing=float(math.degrees(math.atan2(ctr[1], ctr[0]))),
                    width=width, length=length, top=float(np.percentile(pts[:, 2], 97)), why="")
        updeg = UP_DEG if up is None else float(up[int((info["bearing"] + 180) // 5) % 72])
        see_up_to = lidar_h + (dist - 0.10) * math.tan(math.radians(min(updeg, 80)))
        # close up: could this be one leg? (a thin column going on out of view)
        if see_up_to < 1.15 and dist < 1.6:
            real = max(np.percentile(pts[:, 0], 95) - np.percentile(pts[:, 0], 5),
                       np.percentile(pts[:, 1], 95) - np.percentile(pts[:, 1], 5))
            low = pts[:, 2].min()
            if 0.05 <= real <= 0.30 and len(pts) >= 8 and info["top"] > see_up_to - 0.20 and low < see_up_to - 0.25:
                legs.append(info)
                continue
        if length > 2.0 or len(grp) > 150:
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
        edges = np.arange(0.3, max(hi - 0.1, 0.5), 0.2)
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
            cw = float(np.ptp((chest[:, :2] - ctr) @ np.array([-ax[1], ax[0]])))
            cl = float(np.ptp((chest[:, :2] - ctr) @ ax))
            if max(cw, cl) < 0.18:
                info["why"] = f"only {max(cw, cl):.2f} m wide at chest height (a pole?)"
                rej.append(info)
                continue
        elif hi > 1.1:
            info["why"] = "nothing at chest height"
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
            info["why"] = f"something else within {ALONE:.1f} m (part of a wall/furniture?)"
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


# ---------------------------------------------------------------- picture
def draw(p, cands, rej, size=480, span=6.0):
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
    for lst, col in ((rej, (240, 150, 30)), (cands, (20, 170, 60))):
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


def cam_picture(img, cands, rej):
    """The camera picture with a line where each LiDAR blob should be
    (green = person candidate, orange = rejected). Approximate: the camera
    and the LiDAR are not at exactly the same spot."""
    img = img.copy()
    h, w = img.shape[:2]
    for lst, col in ((rej, (240, 150, 30)), (cands, (20, 200, 60))):
        for c in lst:
            if c["x"] <= 0.2:
                continue                                  # behind: not in the picture
            u = int(round(w / 2 - CAM_FX * c["y"] / c["x"]))
            if 2 <= u < w - 2:
                img[:, u - 1:u + 2] = col
    return img


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>people check</title>
<style>body{font-family:sans-serif;margin:16px}img{border:1px solid #ccc}
td{padding:2px 10px}</style></head><body>
<h3>People check - the robot does not move</h3>
<div style="display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start">
<div><b>LiDAR, from above</b> (blue = robot, real size, facing up; rings every 1 m)<br>
<img id="p" width="480" height="480"></div>
<div><b>Camera</b> (line = where the LiDAR blob is: green person?, orange no)<br>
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
                    body = png_bytes(cam_picture(cam, state.get("cands", []), state.get("rej", [])))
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


def listing(cands, rej, info):
    rows = [f"<p>{info}</p><table><tr><th></th><th>distance</th><th>direction</th>"
            "<th>width</th><th>top</th><th></th></tr>"]
    for c in cands:
        rows.append(f"<tr style='color:#128a3c'><td><b>PERSON?</b></td><td>{c['dist']:.2f} m</td>"
                    f"<td>{c['bearing']:+.0f} deg</td><td>{c['width']:.2f} m</td><td>{c['top']:.2f} m</td>"
                    f"<td>{c['why']}</td></tr>")
    for c in rej[:8]:
        rows.append(f"<tr style='color:#c06a00'><td>no</td><td>{c['dist']:.2f} m</td>"
                    f"<td>{c['bearing']:+.0f} deg</td><td>{c['width']:.2f} m</td><td>{c['top']:.2f} m</td>"
                    f"<td>{c['why']}</td></tr>")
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
    follow = Follow()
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
        frames.append(buf)
        del frames[:-5]                                     # ~0.5 s of points
        p = np.vstack(frames)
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
        cands, rej = detect_people(pl, -c, view_limit(R) if R is not None else None)
        cands = follow.update(pl, cands, now)
        info = (f"LiDAR {-c:.2f} m above the floor, {'IMU-levelled' if R is not None else 'NO IMU'}, "
                f"{len(p)} points")
        st["png"] = png_bytes(draw(pl, cands, rej))
        st["cands"], st["rej"] = cands, rej
        st["html"] = listing(cands, rej, info)
        if now - st["last_print"] > 0.5:
            st["last_print"] = now
            if cands:
                print("  ".join(f"PERSON? {c_['dist']:.1f} m {c_['bearing']:+.0f} deg "
                                f"(w {c_['width']:.2f}, top {c_['top']:.2f})" for c_ in cands), flush=True)
            else:
                near = [r_ for r_ in rej if r_["dist"] < 5]
                print("nobody" + (f"   (nearest no: {near[0]['dist']:.1f} m, {near[0]['why']})" if near else ""),
                      flush=True)

    def on_color(m):
        try:
            img = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(m.height, m.width, -1)
            img = img[::2, ::2, :3]
            if m.encoding.lower().startswith("bgr"):
                img = img[:, :, ::-1]
            st["cam"] = np.ascontiguousarray(img)
        except Exception:  # noqa  (a bad picture must not stop the check)
            pass

    node.create_subscription(Image, "/camera/color/image_raw", on_color, qos)
    node.create_subscription(Imu, "/livox/imu", on_imu, qos)
    node.create_subscription(PointCloud2, "/livox/lidar", on_cloud, qos)
    print("People check: the robot does not move. Picture: http://192.168.1.10:8081  (Ctrl+C to quit)",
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
