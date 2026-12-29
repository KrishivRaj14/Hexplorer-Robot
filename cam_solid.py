#!/usr/bin/env python3
"""cam_solid.py - depth camera: solid things standing on the floor, never the floor.

Works on any floor (shiny, matt, patterned), because it looks at the shape:
  1. In every picture it finds the floor. Seen by a depth camera, a flat floor is
     always one plane: 1/depth = A*y + B + C*x. It is found again in each picture, so
     it does not matter when the robot leans; if there is too little floor to see
     (shiny: no depth) it uses the last floor it found.
  2. Everything on that plane or below it (reflections) is floor.
  3. What sticks up more than ~5 cm is an obstacle, if it is SOLID: many neighbouring
     pixels at the same distance, not loose dots, and in 2 of the last 3 pictures.
Used by roam.py. Keeps a few raw pictures in ~/cam_samples to check it later.
"""
import math
import os
import time

import numpy as np

X0, X1, Y0, Y1 = 20, 620, 80, 380          # part of the picture used (its bottom: ~0.4 m ahead)
FX, STRIPS = 337.0, 8
Z_MIN, Z_MAX = 0.5, 3.0                    # m
UP = 0.05                                  # m above the floor: obstacle (+ 2.5 cm per m further away)
H_RANGE, P_RANGE = (0.12, 0.50), (-2.0, 25.0)        # camera height (m), looking down (deg)
FILE = os.path.expanduser("~/.cam_floor.npy")

_u = (np.arange(X0, X1, 2) - 320.0) / FX
_v = (np.arange(Y0, Y1, 2) - 240.0) / FX
XX, YY = np.meshgrid(_u, _v)


def plane(h, pitch, roll=0.0):
    p = math.radians(pitch)
    return np.array([math.cos(p) / h, math.sin(p) / h, math.sin(math.radians(roll)) / h])


def height_pitch(q):
    h = 1.0 / math.sqrt(float(q @ q))
    return h, math.degrees(math.atan2(q[1], q[0]))


class Solid:
    def __init__(self):
        self.floor, self.sure, self.hist, self.rng = plane(0.18, 6.0), False, [], np.random.default_rng(0)
        try:
            q = np.load(FILE)
            if self.possible(q):
                self.floor, self.sure = q, True
        except (OSError, ValueError):
            pass
        self.lost = 0
        self.seen_floor, self.saved, self.sample_t, self.samples = False, 0.0, 0.0, 0

    def possible(self, q):
        if q.shape != (3,) or not np.isfinite(q).all() or q[0] <= 0:
            return False
        h, p = height_pitch(q)
        ok = H_RANGE[0] < h < H_RANGE[1] and P_RANGE[0] < p < P_RANGE[1] and abs(q[2]) * h < 0.15
        if ok and self.sure:                          # the camera does not jump: near the floor it knows
            h0, p0 = height_pitch(self.floor)
            ok = abs(h - h0) < 0.06 and abs(p - p0) < 7.0
        return ok

    def find_floor(self, x, y, iz):
        """RANSAC for the floor plane in 1/depth."""
        self.seen_floor = False
        n = len(iz)
        if n < 400:
            return
        k = self.rng.choice(n, min(n, 2500), replace=False)
        M, t = np.c_[y[k], np.ones(len(k)), x[k]], iz[k]
        best, best_n = None, 0
        tries = [self.floor] + [None] * 70
        for q in tries:
            if q is None:
                i = self.rng.integers(0, len(k), 3)
                try:
                    q = np.linalg.solve(M[i], t[i])
                except np.linalg.LinAlgError:
                    continue
                if not self.possible(q):
                    continue
            e = np.abs(M @ q - t) < 0.02 + 0.02 * t
            if e.sum() > best_n:
                best, best_n = q, int(e.sum())
        if best is None or best_n < max(200, 0.15 * len(k)):
            return
        for _ in range(3):
            e = np.abs(M @ best - t) < 0.02 + 0.02 * t
            if e.sum() < 150 or np.ptp(M[e, 0]) < 0.06:         # only a thin strip of floor: not enough
                return
            q = np.linalg.lstsq(M[e], t[e], rcond=None)[0]
            if not self.possible(q):
                return
            best = q
        self.floor = best if not self.sure else 0.5 * self.floor + 0.5 * best
        self.seen_floor = self.sure = True
        if time.time() - self.saved > 30:
            self.saved = time.time()
            try:
                np.save(FILE, self.floor)
            except OSError:
                pass

    def look(self, depth_mm):
        """-> 8 distances (m, straight ahead), one per strip: nearest solid thing;
        4.0 = floor seen and nothing on it; None = sees nothing there."""
        z = depth_mm[Y0:Y1:2, X0:X1:2].astype(np.float32) / 1000.0
        ok = (z > Z_MIN) & (z < Z_MAX)
        # solid: most neighbours (5 x 5) are there and at the same distance
        same = np.zeros(z.shape, np.int8)
        for a in (-2, -1, 0, 1, 2):
            for b in (-2, 0, 2):
                s = np.roll(np.roll(z, a, 0), b, 1)
                same += np.abs(s - z) < 0.02 + 0.03 * z
        firm = ok & (same >= 11)
        iz = np.where(ok, 1.0 / np.maximum(z, 0.1), 0.0)
        self.find_floor(XX[firm], YY[firm], iz[firm])
        self.lost = 0 if self.seen_floor else self.lost + 1
        if self.lost > 60:                            # not where it thought for long: search everywhere again
            self.sure, self.lost = False, 0
        h, p = height_pitch(self.floor)
        up = h * (1.0 - z * (self.floor[0] * YY + self.floor[1] + self.floor[2] * XX))       # m above the floor
        p = math.radians(p)
        ahead = z * (math.cos(p) - YY * math.sin(p))
        thing = firm & (up > UP + 0.025 * ahead)
        base = ok & (np.abs(up) < 0.05)
        out, edges = [], np.linspace(0, z.shape[1], STRIPS + 1).astype(int)
        for i in range(STRIPS):
            s = slice(edges[i], edges[i + 1])
            d = np.sort(ahead[:, s][thing[:, s]])
            got = None
            # nearest 15 cm thick layer with as many pixels as a thing of ~6 x 6 cm has
            for d0 in np.arange(0.4, 2.6, 0.05):
                c = np.searchsorted(d, (d0, d0 + 0.15))
                if c[1] - c[0] >= max(25, 0.8 * (0.06 * FX / 2 / (d0 + 0.07)) ** 2):
                    got = float(d[c[0] + (c[1] - c[0]) // 10])
                    break
            out.append(got if got is not None else 4.0 if base[:, s].sum() > 60 else None)
        self.hist = (self.hist + [out])[-3:]
        # in 2 of the last 3 pictures (this one included, or it was there twice just before)
        res = []
        for i in range(STRIPS):
            q = [o[i] for o in self.hist if o[i] is not None and o[i] < 3.9]
            res.append(min(q[-2:]) if len(q) >= 2 and max(q[-2:]) - min(q[-2:]) < 0.35 else
                       (out[i] if out[i] is None or out[i] > 3.9 or out[i] > 1.2 else 4.0))
        return res

    def sample(self, depth_mm, strips):
        """Every 5 s one raw picture (the last 40) to ~/cam_samples."""
        now = time.time()
        if now - self.sample_t < 5.0:
            return
        self.sample_t = now
        try:
            d = os.path.expanduser("~/cam_samples")
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(f"{d}/{self.samples % 40:02d}.npz", depth=depth_mm, floor=self.floor, t=now,
                                strips=np.array([np.nan if v is None else v for v in strips]))
            self.samples += 1
        except OSError:
            pass
