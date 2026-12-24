#!/usr/bin/env python3
"""explore.py - cover the whole floor by FOLLOWING A PLANNED PATH on a map.

  bash ~/robot_start.sh --explore --minutes 10
  Map and path: http://192.168.1.10:8080      (saved to ~/explore_map.png)

How it works:
  1. MAP    the LiDAR draws walls (black) and floor it can see (yellow). Floor
            within 2 m of where the robot walked turns green = covered
            (each room and pathway once, not every corner).
  2. PLAN   one chunk at a time (~8 m): nearest yellow floor, then the next
            nearest, ... keeping away from walls where there is room.
  3. FOLLOW it walks exactly that path. The chunk does not change on the way.
  4. BLOCKED something in the way: stop, look again for 1 s. Gone: walk on.
            Still there: go around it and rejoin the same path.
  5. The chunk is finished: plan the next. No yellow and no open edge (where the
            map just ends, e.g. round a bend) left that it can reach: done.

Meets a person within 2.25 m: stops, turns to them, boxes (front legs punch; only
if 0.7 m ahead and 30 deg to each side is clear), turns back and goes on along the
same path (greet.py, dance.py; people_check.py finds them, its
page is http://192.168.1.10:8081). Off with: robot_start.sh --explore --no-dance

Uses the sensors, live view and safe ending (lie down, damping) of wander.py,
which must be in the same folder and is not changed.

Does NOT see: stairs going down, and glass. Block those off.
"""
import heapq
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dance  # noqa: E402
import greet  # noqa: E402
import wander as w  # noqa: E402

CELL = 0.10            # map squares (m)
RANGE = 8.0            # how far the LiDAR draws the map (m)
COVER = 2.0            # floor this close to the robot (and in view) counts as covered (m);
                       # 1.0 = every corner, 2.0 = visit each room and pathway once
CLEAR = 0.30           # path keeps at least this from obstacles (robot half width 0.235)
SPIN = 0.50            # prefers stops where it has room to turn round (its corners reach 0.49)
THIN_PATCH = 60        # thin pathways (0.65-1 m wide) have less floor: 0.6 m2 is enough there
COMFORT = 0.70         # ... and prefers this much where there is room
CHUNK = 8.0            # length of one planned chunk (m)
MIN_PATCH = 100        # ignore leftover yellow patches smaller than this (squares, 1 m2)
RECHECK = 1.0          # s of fresh LiDAR before going around something
CAM_FAR = 1.0          # low things seen by the camera closer than this go on the map (floor reads ~1.3-1.5)
CAM_KEEP = 600.0       # s: low things only the camera sees stay on the map
HL, HW = w.ROBOT_HALF_LENGTH, w.ROBOT_HALF_WIDTH

_cam = {"n": 0, "t": 0.0, "strips": None, "every": 0.5}      # latest camera strips


def _box_sum(b, r):
    """For every square: how many True squares within r squares (a box)."""
    c = np.pad(np.cumsum(np.cumsum(b.astype(np.int32), 0), 1), ((r + 1, r), (r + 1, r)), mode="edge")
    c[: r + 1, :] = 0
    c[:, : r + 1] = 0
    n = 2 * r + 1
    return c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]


class Mapper:
    """The map, the plan and the picture (runs in the sensor helper). Has the
    same update() / draw() / map_png as wander.py's Explorer, so it plugs in."""

    def __init__(self):
        self.reset()
        self.map_png, self.map_t = None, 0.0
        self.stood = None

    def reset(self):
        self.N = 1000                               # 100 x 100 m, start in the middle
        n = self.N
        self.hits = np.zeros((n, n), np.int8)       # > 3: obstacle
        self.free = np.zeros((n, n), bool)          # floor seen
        self.covered = np.zeros((n, n), bool)
        self.cam_cells = {}                         # (i, j) -> time (camera only)
        self.cam_last, self.cam_n, self.cam_gone = {}, 0, {}
        self.origin = None
        self.trail = []
        self.route = []                             # the chunk: world points every 10 cm
        self.goals = []                             # its stops
        self.at = 0                                 # where on the route the robot is
        self.bad = []                               # spots it could not reach
        self.tries = 0
        self.none_since, self.done = None, False
        self.block_t, self.block_near = None, False
        self.area = (0.0, 0.0)
        self.note = "looking around"
        self.poses = []
        self.move, self.moves, self.seg, self.move_t = None, [], None, 0.0
        self.no_side, self.jammed = False, False
        self.jams, self.nogo = [], []
        self.stuck = None
        self.t0 = None

    # ---- helpers
    def ij(self, x, y):
        return (int(math.floor((x - self.origin[0]) / CELL)) + self.N // 2,
                int(math.floor((y - self.origin[1]) / CELL)) + self.N // 2)

    def xy(self, i, j):
        return ((i - self.N // 2 + 0.5) * CELL + self.origin[0],
                (j - self.N // 2 + 0.5) * CELL + self.origin[1])

    # ---- 1. the map
    def add_lidar(self, x, y, yaw, pts):
        """pts: obstacle points (LiDAR frame). Squares hit count up; squares the
        LiDAR sees past count down (so a person who left disappears)."""
        n = self.N
        c, s = math.cos(yaw), math.sin(yaw)
        r = np.hypot(pts[:, 0], pts[:, 1]) if len(pts) else np.zeros(0)
        # the network cable shows up just behind the robot: no new obstacles there
        ok = (r < RANGE) & ~((pts[:, 0] < -0.3) & (r < 1.3) & (np.abs(pts[:, 1]) < 0.7)) if len(pts) else r > 0
        # while turning, a small delay smears far walls: only draw near ones then
        old = [q for q in self.poses if 0.25 < time.time() - q[0] < 0.8]
        if old and abs(w.wrap(yaw - old[-1][3])) > math.radians(1.5):
            ok &= r < 2.0
        p, r = pts[ok], r[ok]
        near = np.full(360, np.inf)
        if len(pts):                                   # (everything blocks the view, cable too)
            b = np.floor(np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))).astype(int) % 360
            np.minimum.at(near, b, np.hypot(pts[:, 0], pts[:, 1]))
        # nothing came back from a direction: unknown, not open (right next to a
        # wall the LiDAR cannot see it, and floor would leak through the wall)
        empty = np.isinf(near)
        near = np.where(empty, 0.0, near)
        i0, j0 = self.ij(x, y)
        k = int(RANGE / CELL)
        a0, a1, b0, b1 = max(i0 - k, 0), min(i0 + k, n), max(j0 - k, 0), min(j0 + k, n)
        gx = (np.arange(a0, a1) - n // 2 + 0.5) * CELL + self.origin[0] - x
        gy = (np.arange(b0, b1) - n // 2 + 0.5) * CELL + self.origin[1] - y
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        rx, ry = c * GX + s * GY, -s * GX + c * GY
        R = np.hypot(rx, ry)
        A = np.floor(np.degrees(np.arctan2(ry, rx))).astype(int) % 360
        seen = R < near[A] - 0.15
        H = self.hits[a0:a1, b0:b1]
        # walls already on the map block the view too (right next to a wall the
        # LiDAR itself does not see it, and would "see" floor behind it)
        wall = np.full(360, np.inf)
        o = H > 3
        for sh in (-0.05, 0.0, 0.05):                  # a square is wider than one direction up close
            aa = np.arctan2(ry[o], rx[o]) + sh / np.maximum(R[o], 0.1)
            np.minimum.at(wall, np.floor(np.degrees(aa)).astype(int) % 360, R[o])
        floor = seen & (R < wall[A])
        # it cannot see right around its own body: nothing is erased there
        own = (np.abs(ry) < 0.45) & (rx > -1.3) & (rx < 0.75)
        # erase only what it really sees past (not where nothing came back at all)
        m = (R < np.where(empty, 0.0, near)[A] - 0.12) & ~own
        H[m] = np.maximum(H[m] - 1, 0)
        if len(p):
            wx, wy = x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]
            I = np.floor((wx - self.origin[0]) / CELL).astype(int) + n // 2
            J = np.floor((wy - self.origin[1]) / CELL).astype(int) + n // 2
            q = (I >= 0) & (I < n) & (J >= 0) & (J < n)
            u, cnt = np.unique(I[q] * n + J[q], return_counts=True)
            u = u[cnt >= 2]
            I, J = u // n, u % n
            self.hits[I, J] = np.minimum(self.hits[I, J] + 3, 20)
        F = self.free[a0:a1, b0:b1]
        F |= floor
        # covered: floor within COVER of the body centre that it can really see
        bx, by = rx + w.LIDAR_AHEAD, ry
        self.covered[a0:a1, b0:b1] |= (np.hypot(bx, by) < COVER) & (floor | (own & F)) & (H <= 3)

    def add_camera(self, now):
        """Low things the LiDAR does not see: a strip in the robot's path closer
        than 1 m, in two pictures in a row, robot not turning fast."""
        if _cam["n"] == self.cam_n or _cam["strips"] is None:
            return
        self.cam_n = _cam["n"]
        old = [q for q in self.poses if now - q[0] <= 2.5]
        cells = {}
        if old:
            late = 0.2 if _cam["every"] < 0.25 else 1.0
            _, x_, y_, yaw_ = min(old, key=lambda q: abs(now - late - q[0]))
        if old and max(abs(w.wrap(q[3] - old[-1][3])) for q in old) < math.radians(25):
            # the old camera program is about 1 s late, the fast one 0.2 s: use
            # where the robot was when the picture was taken
            x, y, yaw = x_, y_, yaw_
            for v, an in zip(_cam["strips"], w.strip_angles()):
                if v is None or v > CAM_FAR:
                    continue
                lat = v * math.tan(an)
                for dv in (0.0, 0.1):
                    fx = v + dv
                    cells[self.ij(x + math.cos(yaw) * fx - math.sin(yaw) * lat,
                                  y + math.sin(yaw) * fx + math.cos(yaw) * lat)] = now
        for (i, j) in cells:
            if (self.hits[max(i - 2, 0): i + 3, max(j - 2, 0): j + 3] > 3).any():
                continue                                    # the LiDAR has it already
            if any((i + di, j + dj) in self.cam_last for di in (-1, 0, 1) for dj in (-1, 0, 1)):
                for di in (-1, 0, 1):                       # it only sees part of the thing: mark it bigger
                    for dj in (-1, 0, 1):
                        self.cam_cells[(i + di, j + dj)] = now
        self.cam_last = cells
        # the camera sees floor further than a purple square, straight at it: not there (any more)
        if old and self.cam_cells:
            c, s = math.cos(yaw_), math.sin(yaw_)
            ang = w.strip_angles()
            for (i, j) in list(self.cam_cells):
                wx, wy = self.xy(i, j)
                fx, fy = c * (wx - x_) + s * (wy - y_), -s * (wx - x_) + c * (wy - y_)
                if not 0.65 < fx < CAM_FAR + 0.1 or self.cam_cells[(i, j)] == now:
                    continue
                k = int(np.argmin([abs(math.atan2(fy, fx) - an) for an in ang]))
                v = _cam["strips"][k]
                if abs(math.atan2(fy, fx) - ang[k]) < 0.1 and v is not None and v > fx + 0.25:
                    self.cam_gone[(i, j)] = self.cam_gone.get((i, j), 0) + 1
                    if self.cam_gone[(i, j)] >= 3:
                        del self.cam_cells[(i, j)], self.cam_gone[(i, j)]
        for c_ in [c_ for c_, t in self.cam_cells.items() if now - t > CAM_KEEP]:
            del self.cam_cells[c_]

    # ---- 2. planning
    def window(self, cx, cy):
        """The used part of the map as arrays: occupied, clearance, free, yellow."""
        known = self.free | (self.hits > 3)
        I, J = np.flatnonzero(known.any(1)), np.flatnonzero(known.any(0))
        ci, cj = self.ij(cx, cy)
        a0, a1 = max(min(I[0], ci) - 8, 0), min(max(I[-1], ci) + 9, self.N)
        b0, b1 = max(min(J[0], cj) - 8, 0), min(max(J[-1], cj) + 9, self.N)
        occ = self.hits[a0:a1, b0:b1] > 3
        for (i, j) in self.cam_cells:
            if a0 <= i < a1 and b0 <= j < b1:
                occ[i - a0, j - b0] = True
        rad = int(COMFORT / CELL)
        P = np.pad(occ, rad)
        clr = np.full(occ.shape, 9.0, np.float32)
        off = [(di, dj) for di in range(-rad, rad + 1) for dj in range(-rad, rad + 1)
               if math.hypot(di, dj) * CELL <= COMFORT]
        for di, dj in sorted(off, key=lambda o: -math.hypot(*o)):
            clr[P[rad + di: rad + di + occ.shape[0], rad + dj: rad + dj + occ.shape[1]]] = math.hypot(di, dj) * CELL
        free = self.free[a0:a1, b0:b1] & ~occ
        yellow = free & ~self.covered[a0:a1, b0:b1]
        # where the robot stands counts as floor, even if tight
        si, sj = ci - a0, cj - b0
        gi, gj = np.ogrid[:occ.shape[0], :occ.shape[1]]
        here = np.hypot(gi - si, gj - sj) * CELL
        go = (free & (clr >= CLEAR)) | ((here < 0.5) & ~occ & (clr >= 0.15)) | (here < 0.15)
        for bx, by in self.nogo:
            bi, bj = self.ij(bx, by)
            go &= (np.hypot(gi - (bi - a0), gj - (bj - b0)) * CELL > 0.35) | (here < 0.3)
        for bx, by in self.bad:
            bi, bj = self.ij(bx, by)
            yellow &= np.hypot(gi - (bi - a0), gj - (bj - b0)) * CELL > 0.7
        # open edges: floor it can walk to where the map just ends (round a bend,
        # through a door) - unless it has already been right there
        F = self.free[a0:a1, b0:b1]
        unk = np.pad(~F & ~(self.hits[a0:a1, b0:b1] > 3), 1)
        edge = F & ~occ & (unk[2:, 1:-1] | unk[:-2, 1:-1] | unk[1:-1, 2:] | unk[1:-1, :-2])
        near = np.zeros(occ.shape, bool)
        for tx, ty in self.trail[::4] + self.trail[-1:]:
            ti, tj = self.ij(tx, ty)
            ti, tj, q = ti - a0, tj - b0, 8
            near[max(ti - q, 0): max(ti + q + 1, 0), max(tj - q, 0): max(tj + q + 1, 0)] = True
        for bx, by in self.bad:
            bi, bj = self.ij(bx, by)
            edge &= np.hypot(gi - (bi - a0), gj - (bj - b0)) * CELL > 0.7
        edge &= _box_sum(edge, 3) >= 4                     # at least ~0.4 m of open edge
        edge = go & (_box_sum(edge, 2) > 0) & ~near        # where it can stand next to it
        cost = 1.0 + np.where(clr < COMFORT, 6.0 * (COMFORT - clr) / COMFORT, 0.0)
        return dict(a0=a0, b0=b0, go=go, cost=cost, clr=clr, yellow=yellow, occ=occ, edge=edge)

    @staticmethod
    def search(W, start, is_goal, extra=0.0, bias=None):
        """Cheapest path (Dijkstra) from start to the first goal square; with
        extra > 0 it looks a bit further and takes the best by cost + bias."""
        go, cost = W["go"], W["cost"]
        nx, ny = go.shape
        G, C, T = go.ravel().tolist(), cost.ravel().tolist(), is_goal.ravel().tolist()
        s = start[0] * ny + start[1]
        dist, par, done = {s: 0.0}, {s: -1}, set()
        h, best, limit = [(0.0, s)], None, None
        nb = [(1, 0, CELL), (-1, 0, CELL), (0, 1, CELL), (0, -1, CELL)] + \
             [(a, b, CELL * 1.4142) for a in (1, -1) for b in (1, -1)]
        while h:
            d, k = heapq.heappop(h)
            if k in done:
                continue
            done.add(k)
            if limit is not None and d > limit:
                break
            if T[k]:
                if limit is None:
                    limit = d + extra
                sc = d + (bias(*divmod(k, ny)) if bias else 0.0)
                if best is None or sc < best[0]:
                    best = (sc, k)
                if extra <= 0:
                    break
            i, j = divmod(k, ny)
            for di, dj, l_ in nb:
                a, b = i + di, j + dj
                if not (0 <= a < nx and 0 <= b < ny):
                    continue
                q = a * ny + b
                if not G[q] or (di and dj and not (G[i * ny + b] and G[a * ny + j])):
                    continue
                nd = d + l_ * 0.5 * (C[k] + C[q])
                if nd < dist.get(q, 1e18):
                    dist[q], par[q] = nd, k
                    heapq.heappush(h, (nd, q))
        if best is None:
            return None
        out, k = [], best[1]
        while k != -1:
            out.append(divmod(k, ny))
            k = par[k]
        return out[::-1]

    def plan_chunk(self, cx, cy, yaw):
        """Nearest yellow floor, then the nearest from there, ... up to CHUNK m."""
        W = self.window(cx, cy)
        a0, b0, yellow, edge = W["a0"], W["b0"], W["yellow"].copy(), W["edge"].copy()
        gi, gj = np.ogrid[:yellow.shape[0], :yellow.shape[1]]
        si, sj = self.ij(cx, cy)
        cur, head = (si - a0, sj - b0), yaw
        path, goals, length = [cur], [], 0.0
        while length < CHUNK and len(goals) < 8:
            # worth a visit: a good patch of yellow around it (big ones first)
            around = _box_sum(yellow, 8)
            leg = None
            # first where it can turn round, then thin pathways too
            for need, room in ((150, SPIN), (MIN_PATCH, SPIN), (THIN_PATCH, CLEAR)):
                target = ((yellow & (around >= need)) | edge) & W["go"] & (W["clr"] >= room)
                if not target.any():
                    continue

                def bias(i, j, c_=cur, h_=head):
                    return 0.5 * abs(w.wrap(math.atan2(j - c_[1], i - c_[0]) - h_))
                leg = self.search(W, cur, target, extra=1.0, bias=bias)
                if leg:
                    break
            if not leg:
                break
            path += leg[1:]
            length += len(leg) * CELL
            goals.append(self.xy(leg[-1][0] + a0, leg[-1][1] + b0))
            for i, j in leg[::3] + [leg[-1]]:        # this part will be covered on the way
                away = np.hypot(gi - i, gj - j) * CELL
                yellow &= away > COVER - 0.1
                edge &= away > 1.0
            if len(leg) > 5:
                head = math.atan2(leg[-1][1] - leg[-6][1], leg[-1][0] - leg[-6][0])
            cur = leg[-1]
        self.route = [self.xy(i + a0, j + b0) for i, j in path] if goals else []
        self.goals, self.at = goals, 0
        return bool(goals)

    def blocked_at(self, W):
        """Index of the first route point ahead that is too close to an obstacle
        (looking 3 m along the path), or None."""
        for k in range(self.at + 2, min(len(self.route), self.at + 30)):
            i, j = self.ij(*self.route[k])
            i, j = i - W["a0"], j - W["b0"]
            if 0 <= i < W["occ"].shape[0] and 0 <= j < W["occ"].shape[1] and W["clr"][i, j] < CLEAR - 0.02:
                return k
        return None

    def go_around(self, W, cx, cy, k):
        """Path from here to where the planned path is free again; the rest of
        the plan stays the same."""
        nx, ny = W["go"].shape
        target = np.zeros((nx, ny), bool)
        idx = {}
        for q in range(k + 1, len(self.route)):
            i, j = self.ij(*self.route[q])
            i, j = i - W["a0"], j - W["b0"]
            if 0 <= i < nx and 0 <= j < ny and W["go"][i, j]:
                target[i, j] = True
                idx[(i, j)] = q                     # (a later pass over the same square wins)
                if len(idx) > 15:
                    break
        if not idx:
            return False
        si, sj = self.ij(cx, cy)
        leg = self.search(W, (si - W["a0"], sj - W["b0"]), target)
        if not leg:
            return False
        rest = self.route[idx[leg[-1]] + 1:]
        self.route = [self.xy(i + W["a0"], j + W["b0"]) for i, j in leg] + rest
        self.at = 0
        return True

    # ---- room around the body
    def body_room(self, cx, cy, yaw, pts):
        """gap ahead of the nose and behind, and how far (deg) it can turn left /
        right without touching anything on the map."""
        ci, cj = self.ij(cx, cy)
        k = 18
        I, J = np.nonzero(self.hits[ci - k: ci + k + 1, cj - k: cj + k + 1] > 3)
        q = [((i - self.N // 2 + 0.5) * CELL + self.origin[0], (j - self.N // 2 + 0.5) * CELL + self.origin[1])
             for i, j in list(zip(I + ci - k, J + cj - k)) + list(self.cam_cells)]
        c, s = math.cos(yaw), math.sin(yaw)
        o = np.array(q, dtype=float).reshape(-1, 2) - [cx, cy]
        o = o[np.hypot(o[:, 0], o[:, 1]) < 1.8]
        fx, fy = c * o[:, 0] + s * o[:, 1], -s * o[:, 0] + c * o[:, 1]
        lane = np.abs(fy) < HW + 0.03
        ahead = fx[lane & (fx > HL - 0.05)] - HL
        behind = -fx[lane & (fx < -HL + 0.05)] - HL
        gap = float(ahead.min()) if len(ahead) else 9.0
        if len(pts):                                   # this very LiDAR frame, not only the map
            px = pts[:, 0] + w.LIDAR_AHEAD - HL
            now_ahead = np.sort(px[(np.abs(pts[:, 1]) < HW + 0.03) & (px > 0)])
            if len(now_ahead) >= 4:
                gap = min(gap, float(now_ahead[3]))
        back = float(behind.min()) if len(behind) else 9.0
        reach = []
        m = 0.05
        inside = (np.abs(fx) < HL + m) & (np.abs(fy) < HW + m)
        for sg in (1, -1):
            out = 180.0
            for dg in range(5, 181, 5):
                ca, sa = math.cos(math.radians(sg * dg)), math.sin(math.radians(sg * dg))
                hit = (np.abs(ca * fx + sa * fy) < HL + m) & (np.abs(-sa * fx + ca * fy) < HW + m) & ~inside
                if hit.any():
                    out = float(dg - 5)
                    break
            reach.append(out)
        z = greet.in_punch_area(fx - HL, fy) & ~inside           # room for boxing, on the map
        self.front = float((fx[z] - HL).min()) - CELL / 2 if z.any() else 9.0
        self.around = np.c_[fx, fy]                    # obstacles near the body, body frame
        return gap, back, reach[0], reach[1]

    # ---- tight spot: shuffle out
    def shuffle(self, cx, cy, yaw):
        """No room to simply turn onto the path: find the quickest little series of
        moves (10 cm ahead / back / sideways, 15 deg turns) for the body's real
        outline, to a pose that faces along the path. Returns [[move, amount (m or deg)], ...]
        or None."""
        n, m, na = 9, 19, 24
        o = self.around
        off = (np.arange(m) - n) * 0.1
        DX, DY = np.meshgrid(off, off, indexing="ij")
        pen = np.zeros((na, m, m))
        for k in range(na):
            c, s = math.cos(k * math.pi / 12), math.sin(k * math.pi / 12)
            if len(o):
                rx = o[:, 0][:, None, None] - DX[None]
                ry = o[:, 1][:, None, None] - DY[None]
                u, v = np.abs(c * rx + s * ry), np.abs(-s * rx + c * ry)
                pen[k] = np.where(((u < HL + 0.02) & (v < HW + 0.02)).any(0), 1e6,
                                  np.where(((u < HL + 0.07) & (v < HW + 0.07)).any(0), 2.0, 0.0))
        # which way the path goes, seen from every position
        rt = np.array(self.route[self.at: self.at + 25])
        c, s = math.cos(yaw), math.sin(yaw)
        rx, ry = c * (rt[:, 0] - cx) + s * (rt[:, 1] - cy), -s * (rt[:, 0] - cx) + c * (rt[:, 1] - cy)
        want = np.zeros((m, m))
        for a in range(m):
            for b in range(m):
                d = np.hypot(rx - off[a], ry - off[b])
                q0 = int(np.argmin(d))
                far = np.flatnonzero(d[q0:] >= 0.5)
                q = q0 + int(far[0]) if len(far) else len(rt) - 1
                want[a, b] = math.atan2(ry[q] - off[b], rx[q] - off[a])
        start = (0, n, n)
        dist, par, done, h = {start: 0.0}, {}, set(), [(0.0, start)]
        while h:
            d, st = heapq.heappop(h)
            if st in done:
                continue
            done.add(st)
            k, a, b = st
            th = k * math.pi / 12
            if st != start and abs(w.wrap(want[a, b] - th)) < math.radians(16):
                a2, b2 = int(round(a + 2 * math.cos(th))), int(round(b + 2 * math.sin(th)))
                if not (0 <= a2 < m and 0 <= b2 < m) or pen[k, a2, b2] < 1e5:
                    out = []
                    while st != start:
                        prev, mv = par[st]
                        amt = 15.0 if mv in "LR" else 0.1 * math.hypot(st[1] - prev[1], st[2] - prev[2])
                        if out and out[-1][0] == mv:
                            out[-1][1] += amt
                        else:
                            out.append([mv, amt])
                        st = prev
                    return out[::-1]
            nxt = [("L", ((k + 1) % na, a, b), 1.75), ("R", ((k - 1) % na, a, b), 1.75)]
            for mv, ang, t in (("F", 0, 0.85), ("B", math.pi, 1.25), ("SL", math.pi / 2, 1.8), ("SR", -math.pi / 2, 1.8)):
                if mv[0] == "S" and self.no_side:
                    continue
                # whole squares only: go to the square nearest to 10-14 cm that way
                da, db = int(round(math.cos(th + ang) * 1.2)), int(round(math.sin(th + ang) * 1.2))
                nxt.append((mv, (k, a + da, b + db), t * math.hypot(da, db)))
            for mv, q, t in nxt:
                if not (0 <= q[1] < m and 0 <= q[2] < m) or pen[q] > 1e5:
                    continue
                nd = d + t + pen[q] + (0.6 if st != start and par[st][1] != mv else 0.0)
                if nd < dist.get(q, 1e18):
                    dist[q], par[q] = nd, (st, mv)
                    heapq.heappush(h, (nd, q))
        return None

    def aim_point(self, cx, cy):
        """The point of the path 0.5 m further on."""
        for q in self.route[self.at:]:
            if math.hypot(q[0] - cx, q[1] - cy) >= 0.5:
                return q
        return self.route[-1]

    def tight_spot(self, cx, cy, yaw, gap, back, rl, rr, now):
        """Sets self.move: the shuffle move to make now, or None (just follow).
        Once worked out, a shuffle is carried out to its end."""
        self.move = None
        if not self.route or self.done:
            self.moves = []
            return
        if self.moves:
            mv, amt = self.moves[0]
            x0, y0, h0, t0 = self.seg
            if mv in "LR":
                did = math.degrees(w.wrap(yaw - h0)) * (1 if mv == "L" else -1) + 4      # it coasts a little
            else:
                a = h0 + {"F": 0, "B": math.pi, "SL": math.pi / 2, "SR": -math.pi / 2}[mv]
                did = (cx - x0) * math.cos(a) + (cy - y0) * math.sin(a) + 0.01
            slow = now - t0 > (amt / 4.0 if mv in "LR" else amt / 0.025) + 3.0
            if slow and mv in ("SL", "SR") and did < 0.04:
                self.no_side = True                    # side steps do not work on this robot
            if did >= amt:
                self.moves.pop(0)
                self.seg = (cx, cy, yaw, now)
            elif slow or (mv == "F" and gap < 0.05) or (mv == "B" and back < 0.05):
                self.moves = []                        # did not work out: think again
            if self.moves:
                self.move = self.moves[0][0]
                return
        p = self.aim_point(cx, cy)
        deg = math.degrees(w.wrap(math.atan2(p[1] - cy, p[0] - cx) - yaw))
        can = (deg if deg > 0 else 360 + deg) <= rl or (-deg if deg < 0 else 360 - deg) <= rr
        if (abs(deg) > 35 and not can) or (gap < 0.20 and (abs(deg) < 12 or not can)):
            if now - self.move_t > 0.5:
                self.move_t = now
                # shuffling again and again at the same place: the body does not fit through
                # there. Treat it as closed and plan without it.
                self.jams.append((cx, cy))
                if sum(math.hypot(cx - q[0], cy - q[1]) < 0.6 for q in self.jams) >= 6:
                    self.nogo.append(p)
                    self.jams, self.route, self.moves, self.move = [], [], [], None
                    self.note = "does not fit through here: going somewhere else"
                    return
                self.moves = self.shuffle(cx, cy, yaw) or []
                self.seg = (cx, cy, yaw, now)
                self.jammed = not self.moves
            self.move = self.moves[0][0] if self.moves else ("none" if self.jammed else None)

    @staticmethod
    def greeting(now):
        try:
            with open(greet.FLAG) as fh:
                t, what = fh.read().split()
                return what if 0 <= now - float(t) < 1.0 else None
        except (OSError, ValueError):
            return None

    # ---- every LiDAR frame
    def update(self, x, y, yaw, mem, pts):
        now = time.time()
        stood = w.read_state()
        if stood is not None and stood != self.stood and now - stood > 1.0:
            self.stood = stood                       # just stood up: LiDAR is higher now, new map
            self.reset()
        if self.origin is None:
            self.origin, self.t0 = (x, y), now
        cx, cy = x - w.LIDAR_AHEAD * math.cos(yaw), y - w.LIDAR_AHEAD * math.sin(yaw)
        self.poses.append((now, x, y, yaw))
        self.poses = [q for q in self.poses if now - q[0] < 3.0]
        self.pts_now = (x, y, yaw, pts)
        meeting = self.greeting(now)                 # busy with a person: the path stays as it is
        lying = self.stood is not None and stood is None    # finished, lying down: the camera is too low
        if meeting == "box" or lying:                # its own punching legs do not belong on the map
            self.cam_n = _cam["n"]
        else:
            self.add_lidar(x, y, yaw, pts)
            self.add_camera(now)
        if not self.trail or math.hypot(cx - self.trail[-1][0], cy - self.trail[-1][1]) > 0.1:
            self.trail.append((cx, cy))
        if meeting:
            self.stuck, self.moves, self.move, self.block_t = None, [], None, None
        elif self.stood is not None and now - self.t0 > 1.5:
            self.think(cx, cy, yaw, now)
        gap, back, rl, rr = self.body_room(cx, cy, yaw, pts)
        if not meeting:
            self.tight_spot(cx, cy, yaw, gap, back, rl, rr, now)
        k = self.at
        ahead = self.route[k: k + 40: 2] + self.route[k + 40:: 10][:5]
        if self.route:
            ahead = ahead + [self.route[-1]]
        yel = self.free & ~self.covered & (self.hits <= 3) if now - getattr(self, "cnt_t", 0) > 2 else None
        if yel is not None:
            self.cnt_t = now
            self.area = (float(self.covered.sum()) * CELL * CELL, float(yel.sum()) * CELL * CELL)
        return dict(route=[[round(p[0], 2), round(p[1], 2)] for p in ahead], done=self.done,
                    move=self.move, aim=self.aim_point(cx, cy) if self.route else None,
                    wait=self.block_t is not None and self.block_near, gap=round(gap, 2), back=round(back, 2), front=round(self.front, 2),
                    reach_l=rl, reach_r=rr, note=self.note, n_visited=int(self.area[0] * 4), hint=None)

    def think(self, cx, cy, yaw, now):
        if self.done:
            return
        # where on the path are we (only looks a bit ahead: the path may cross itself)
        if self.route:
            seg = self.route[self.at: self.at + 15]
            self.at += int(np.argmin([math.hypot(p[0] - cx, p[1] - cy) for p in seg]))
            end = self.route[-1]
            if math.hypot(end[0] - cx, end[1] - cy) < 0.35 and len(self.route) - self.at < 8:
                self.route = []                      # chunk finished
        # not getting anywhere for 40 s: give up on this stop
        if self.stuck is None or math.hypot(cx - self.stuck[0], cy - self.stuck[1]) > 0.3 or not self.route:
            self.stuck = (cx, cy, now)
        elif now - self.stuck[2] > 40.0:
            self.bad.append(min(self.goals, key=lambda g: math.hypot(g[0] - cx, g[1] - cy))
                            if self.goals else self.route[-1])
            self.route, self.stuck = [], None
            self.note = "could not get there: skipping that spot"
        if not self.route:
            self.block_t = None
            if self.plan_chunk(cx, cy, yaw):
                self.none_since = None
                self.note = f"new chunk: {len(self.route) * CELL:.0f} m, {len(self.goals)} stops"
                return
            if self.none_since is None:
                self.none_since = now
            if now - self.none_since > 4.0:
                left = self.area[1]
                if (self.bad or self.cam_cells or self.nogo) and self.tries < 3:
                    # before giving up: forget the purple things and the skipped
                    # spots, and look again (real ones come back at once)
                    self.bad, self.nogo, self.jams, self.none_since, self.tries = [], [], [], None, self.tries + 1
                    self.cam_cells, self.cam_gone = {}, {}
                    self.note = "nothing left it can reach: checking the blocked spots again"
                else:
                    self.done = True
                    self.note = (f"done. {left:.0f} m2 of floor it saw is left (yellow): behind gaps under "
                                 f"{2 * CLEAR + 0.05:.2f} m, or small leftovers")
            return
        if now - getattr(self, "chk_t", 0) < 0.4:
            return
        self.chk_t = now
        W = self.window(cx, cy)
        k = self.blocked_at(W)
        # far ahead: keep walking while it looks again; near: stand still
        self.block_near = k is not None and (k - self.at) * CELL < 1.2
        if k is None:
            if self.block_t is not None:
                self.note = "way is clear again: carrying on"
            self.block_t = None
        elif self.block_t is None:
            self.block_t = now
            self.note = "something in the way: looking again"
        elif now - self.block_t >= RECHECK:
            self.block_t = None
            if self.go_around(W, cx, cy, k):
                self.note = "still there: going around it, same plan"
            else:
                self.route = []
                self.note = "no way around: planning a new chunk"

    # ---- the picture
    def draw(self, x, y, yaw, now, path=None):
        if self.origin is None or (self.map_png is not None and now - self.map_t < 0.7):
            return self.map_png
        self.map_t = now
        known = self.free | (self.hits > 3)
        I, J = np.flatnonzero(known.any(1)), np.flatnonzero(known.any(0))
        if not len(I):
            return self.map_png
        a0, a1, b0, b1 = max(I[0] - 5, 0), I[-1] + 6, max(J[0] - 5, 0), J[-1] + 6
        z = max(2, min(8, int(900 / max(a1 - a0, b1 - b0))))          # pixels per 10 cm
        img = np.full((a1 - a0, b1 - b0, 3), 250, np.uint8)
        F, C = self.free[a0:a1, b0:b1], self.covered[a0:a1, b0:b1]
        img[F] = (255, 232, 130)
        img[C] = (170, 226, 170)
        img[self.hits[a0:a1, b0:b1] > 3] = (30, 30, 30)
        for i, j in self.cam_cells:
            if a0 <= i < a1 and b0 <= j < b1:
                img[i - a0, j - b0] = (200, 0, 200)
        img = np.repeat(np.repeat(img, z, 0), z, 1)
        h, wd = img.shape[:2]
        s = z / CELL
        ox = (a0 - self.N // 2) * CELL + self.origin[0]
        oy = (b0 - self.N // 2) * CELL + self.origin[1]

        def blob(px, py, r, col):                          # world -> array (x = row, y = column)
            u, v = int((px - ox) * s), int((py - oy) * s)
            img[max(u - r, 0): max(u + r + 1, 0), max(v - r, 0): max(v + r + 1, 0)] = col
        for p in self.trail:
            blob(p[0], p[1], 0, (40, 140, 60))
        for p in self.route[self.at:]:
            blob(p[0], p[1], max(1, z // 3), (30, 90, 230))
        for g in self.goals:
            blob(g[0], g[1], z // 2 + 2, (230, 120, 20))
        # the robot at its real size, red; nose dark
        cx, cy = x - w.LIDAR_AHEAD * math.cos(yaw), y - w.LIDAR_AHEAD * math.sin(yaw)
        for f in np.arange(-HL, HL + 1e-6, 0.5 / s):
            for l_ in np.arange(-HW, HW + 1e-6, 0.5 / s):
                blob(cx + f * math.cos(yaw) - l_ * math.sin(yaw), cy + f * math.sin(yaw) + l_ * math.cos(yaw),
                     0, (220, 40, 40) if f < HL - 0.15 else (110, 0, 0))
        img = img[::-1, ::-1]                               # start heading up, left is left
        self.map_png = w.png_bytes(img)
        try:
            with open(os.path.expanduser("~/explore_map.png"), "wb") as fh:
                fh.write(self.map_png)
        except OSError:
            pass
        return self.map_png


class Follower:
    """Drives along the path (runs in the walking process, 20 times a second)."""
    STOP_GAP, SLOW_GAP = 0.20, 0.70                  # m in front of the nose

    def __init__(self, a):
        self.a, self.state = a, "WALK"
        self.bad_since = None
        self.cam_t, self.cam_seen = None, 0.0
        self.jam_t = None
        self.note = None
        self.turn_dir = 0
        self.greeter = greet.Greeter(w.say)
        _now["greeter"] = self.greeter

    def step(self, m, use_cam):
        a, now = self.a, time.time()
        bad = None
        if not w.pose_ok(m):
            bad = "pose lost"
        else:
            d, _, src = w.merge(m, use_cam)
            if d is None:
                bad = src
        if bad:
            self.bad_since = self.bad_since or now
            if now - self.bad_since > a.grace:
                return 0.0, 0.0, 0.0, "", f"STOPPED: {bad} for over {a.grace:.0f} s"
            return 0.0, 0.0, 0.0, f"waiting: {bad}", None
        self.bad_since = None
        if m.get("note") != self.note:
            self.note = m.get("note")
            w.say(f"PLAN: {self.note}")
        g = self.greeter.step(m, m["x"] - w.LIDAR_AHEAD * math.cos(m["yaw"]),
                              m["y"] - w.LIDAR_AHEAD * math.sin(m["yaw"]), busy=bool(m.get("move")))
        if g is not None:
            self.state = "WALK"
            return g[0], 0.0, g[1], g[2], None
        if m.get("done"):
            return 0.0, 0.0, 0.0, "", "FINISHED: " + m["note"]
        yaw = m["yaw"]
        cx, cy = m["x"] - w.LIDAR_AHEAD * math.cos(yaw), m["y"] - w.LIDAR_AHEAD * math.sin(yaw)
        gap = m.get("gap", 0.0)

        route = m.get("route") or []
        if not route:
            self.state = "WALK"
            return 0.0, 0.0, 0.0, "standing: planning", None
        if m.get("wait"):
            return 0.0, 0.0, 0.0, "standing: looking again", None

        # tight spot: do the shuffle moves the map worked out
        mv = m.get("move")
        if mv:
            self.state = "WALK"
            if mv == "none":
                self.jam_t = self.jam_t or now
                if now - self.jam_t > 60.0:
                    return 0.0, 0.0, 0.0, "", "STOPPED: boxed in, found no way to move"
                return 0.0, 0.0, 0.0, "standing: boxed in, waiting for room", None
            self.jam_t = None
            vx, vy, wz, txt = {"F": (a.back_speed, 0, 0, "ahead"), "B": (-a.back_speed, 0, 0, "back"),
                               "SL": (0, a.side_speed, 0, "sideways left"), "SR": (0, -a.side_speed, 0, "sideways right"),
                               "L": (0, 0, a.turn_rate, "turning left"), "R": (0, 0, -a.turn_rate, "turning right")}[mv]
            return float(vx), float(vy), float(wz), f"TIGHT SPOT: {txt}", None
        self.jam_t = None

        # aim at the path 0.5 m further on
        aim = m["aim"]
        err = w.wrap(math.atan2(aim[1] - cy, aim[0] - cx) - yaw)
        deg = math.degrees(err)

        # turn on the spot when the path goes off to the side
        if self.state == "TURN" or abs(deg) > 35:
            if abs(deg) < 8:
                self.state, self.turn_dir = "WALK", 0
            else:
                rl, rr = m.get("reach_l", 180.0), m.get("reach_r", 180.0)
                if self.state != "TURN":
                    self.state, self.turn_dir = "TURN", 1 if deg > 0 else -1
                need = deg % 360 if self.turn_dir > 0 else -deg % 360
                if need > 270:                          # just overshot: turn back
                    self.turn_dir, need = -self.turn_dir, 360 - need
                if need > (rl if self.turn_dir > 0 else rr) and 360 - need <= (rr if self.turn_dir > 0 else rl):
                    self.turn_dir, need = -self.turn_dir, 360 - need      # only free the other way round
                return 0.0, 0.0, self.turn_dir * a.turn_rate, f"TURNING to the path, {need:.0f} deg to go", None

        # walk along the path
        if gap < self.STOP_GAP and abs(deg) > 10:
            self.state = "TURN"                        # just not lined up with the path yet
            self.turn_dir = 1 if deg > 0 else -1
            return 0.0, 0.0, 0.0, "", None
        if gap < self.STOP_GAP:
            return 0.0, 0.0, 0.0, f"standing: something {gap:.2f} m in front, looking again", None
        # the camera sees something low and close: its pictures come late, so
        # stand still until the next ones have put it on the map (or not)
        near_cam = src == "camera"
        if near_cam:
            self.cam_seen = now
            self.cam_t = self.cam_t or now
            if now - self.cam_t < 2.0:
                return 0.0, 0.0, 0.0, f"standing: camera sees something low at {d:.2f} m, looking again", None
        elif self.cam_t and now - self.cam_seen > 3.0:
            self.cam_t = None
        v = a.speed if gap > self.SLOW_GAP and abs(deg) < 25 and not near_cam else a.slow_speed
        wz = max(-a.turn_rate, min(a.turn_rate, 1.0 * err))
        if (m.get("reach_l", 180.0) if wz > 0 else m.get("reach_r", 180.0)) < 10:
            wz = 0.0                                   # a corner beside the body: past it first, then turn
        return v, 0.0, wz, f"{'WALKING' if v == a.speed else 'SLOW'} on the path, {min(gap, 9):.1f} m free ahead", None


# ---------------------------------------------------------------- plug into wander.py
_lidar_analyze, _cam_analyze, _view_info = w.lidar_analyze, w.cam_analyze, w.view_info


def lidar_analyze(pts, a, rng, plane, keep=None):
    k = {"view": True}
    out = _lidar_analyze(pts, a, rng, plane, k)
    if keep is not None:
        keep.update(k)
        keep["obst4"] = k.get("band", np.zeros((0, 2)))       # the map uses the full range
    return out


def cam_analyze(depth_mm):
    out = _cam_analyze(depth_mm)
    now = time.time()
    if _cam["t"]:
        _cam["every"] = 0.8 * _cam["every"] + 0.2 * min(now - _cam["t"], 1.0)
    _cam.update(n=_cam["n"] + 1, t=now, strips=out["c_strips"])
    return out


_now = {"greeter": None}
_wander_loop = w.wander_loop


def wander_loop(a, link, send, hold, use_cam, node=None, rclpy=None):
    """wander.py's loop, plus what greet.py asks for: stand still, box."""
    joy = None
    if node is not None:
        from sensor_msgs.msg import Joy
        joy = node.create_publisher(Joy, "/joy", 1)

    def stick(pose=(0.0, 0.0, 0.0, 0.0), box=False):
        if joy is not None:
            joy.publish(dance.joy_msg(Joy, node.get_clock().now().to_msg(), pose, box))

    def send2(state, vx=0.0, wz=0.0, vy=0.0):
        g = _now["greeter"]
        what, t = g.act() if state == 4 and g is not None else (None, 0.0)
        if what is None:
            if _now.pop("stick", False):
                stick()                                     # joystick back to the middle
            send(state, vx, wz, vy)
            return
        _now["stick"] = True
        if what == "box":                                   # the controller does it by itself: only the
            _now["boxing"] = True                           # button press (RT + D-pad up), no other command
            if t < 0.4:
                stick(box=True)
            elif t < 0.7:
                stick()
        else:
            _now["boxing"] = False
            send(3)
            stick()

    def hold2(state, seconds):
        if _now.pop("stick", False):
            stick()
        if state == 4 and _now.pop("boxing", False):
            state = 3                                       # out of boxing: stand, never walk
        hold(state, seconds)
    return _wander_loop(a, link, send2, hold2, use_cam, node, rclpy)


def view_info(st, a, use_cam):
    d = _view_info(st, a, use_cam)
    if not d["action"].startswith("STOP ("):
        d["action"] = "PLAN: " + str(st.get("note", ""))
    return d


def plug_in():
    w.Explorer, w.Brain, w.wander_loop = Mapper, Follower, wander_loop
    w.lidar_analyze, w.cam_analyze, w.view_info = lidar_analyze, cam_analyze, view_info
    w.__file__ = os.path.abspath(__file__)                    # the sensor helper starts this file
    h = w.VIEW_HTML
    h = h.replace("t-window.lastMap>2000", "t-window.lastMap>700")
    i, j = h.index("<h2>Map of the run"), h.index('<h2 id="stoph">')
    h = h[:i] + h[j:]
    new = ('<h2>Map (<span style="background:#aae2aa">green = covered</span>, '
           '<span style="background:#ffe882">yellow = floor it still has to go to</span>, black = walls, '
           '<span style="color:#1e5ae6">blue = planned path</span>, '
           '<span style="color:#e67814">orange = stops</span>, purple = low thing seen by the camera, '
           '<span style="color:#dc2828">red = robot, real size</span>)</h2>'
           '<img id="map" style="max-width:100%;border:1px solid #ccc">')
    w.VIEW_HTML = h.replace('<div class="row">', new + '<div class="row">', 1)


plug_in()
if __name__ == "__main__":
    sys.exit(w.main())
