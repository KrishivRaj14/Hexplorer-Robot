#!/usr/bin/env python3
"""roam.py - for big open spaces: walk straight, and when something is ahead turn
to the most open side and keep going. No plan, no covering the floor. When it meets
a person it stops, turns to them, boxes, and walks on.

  bash ~/robot_start.sh --roam                # until Ctrl+C
  bash ~/robot_start.sh --roam --minutes 10   # or for a while

  1. walk straight ahead
  2. something within 1.5 m ahead: bend to the most open direction while walking
     (1.5 m wide openings count most, so it stays out of alleys), and keep that heading
  3. closer than 0.6 m: stop and turn on the spot, left or right (all the way round
     only if less than 1.2 m is free ahead and to both sides); no room to turn: back up first
  4. a person within 2.25 m that the CAMERA is sure of: greet.py (turn to where
     they were, check 0.75 m clear ahead (0.55 m to people) and 0.3 m behind, box 8 s, turn away from them and walk on). Off with --no-dance.
The camera adds low things, but never the floor, whatever floor it is (cam_solid.py).
Only what the LiDAR sees right now counts (in 3 of its last 5 pictures, so noise is ignored).
20 % faster than explore.py. Always ends lying down, like wander.py.
"""
import math
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np

import cam_solid
import explore
from explore import _cam, _now, greet, w  # noqa: F401  (the simulator uses them)

FASTER = 1.2              # x the speed of explore.py (0.18 -> 0.216 m/s, close to things 0.12 -> 0.144)
TURN = 0.25               # rad/s
FAR = 4.0                 # m: how far it looks
LOOK_AT = 1.5             # m ahead of the nose: closer -> bend to the most open side
TURN_AT = 0.60            # m ahead of the nose: closer -> turn on the spot (blind below 0.47)
SPACE = 0.75              # m free ahead for boxing (30 deg to each side) ...
SPACE_HUMAN = 0.55        # ... to people only this: just out of reach of its punches (~0.5 m)
SPACE_BACK = 0.30         # m free behind
FRAMES = 3                # green in this many pictures in a row: box in that direction
COOLDOWN = 8.0            # s after boxing before it does it again (until then people are obstacles)
LOST_STOP, LOST_DOWN = 2.0, 5.0      # s without the laptop (Wi-Fi gone): stand still / lie down
CAM_KEEP = 25.0           # s: low things only the camera saw
HL, HW = w.ROBOT_HALF_LENGTH, w.ROBOT_HALF_WIDTH
DIRS = np.arange(-170, 181, 10)


class Roamer(explore.Mapper):
    """Sensor side: the map picture, plus how far it is free in every direction."""

    def think(self, *a):
        self.note = "walking to open space"

    def tight_spot(self, *a):
        self.move = None

    def steady(self, x, y, c, s, pts):
        """Noise filter: only points that were there in 3 of the last 5 LiDAR
        pictures (same 10 cm square or the one next to it)."""
        old = self.__dict__.setdefault("frames", [])
        if len(pts):
            i = np.floor((x + c * pts[:, 0] - s * pts[:, 1]) / 0.1).astype(np.int64)
            j = np.floor((y + s * pts[:, 0] + c * pts[:, 1]) / 0.1).astype(np.int64)
            key = i * 1000003 + j
        else:
            key = np.zeros(0, np.int64)
        n = np.ones(len(key), int)
        around = np.array([a * 1000003 + b for a in (-1, 0, 1) for b in (-1, 0, 1)])
        for f in old:
            n += np.isin(key, f)
        old.append(np.unique((np.unique(key)[:, None] + around).ravel()))
        del old[:-4]
        return pts[n >= min(3, len(old))]

    def update(self, x, y, yaw, mem, pts):
        for k in [k for k, e in mem.cells.items() if time.time() - e[0] > 1.0]:
            del mem.cells[k]                         # no memory (blue squares): only what it sees now
        c, s = math.cos(yaw), math.sin(yaw)
        pts = self.steady(x, y, c, s, pts)
        out = super().update(x, y, yaw, mem, pts)
        cx, cy = x - w.LIDAR_AHEAD * c, y - w.LIDAR_AHEAD * s
        now = time.time()
        if len(pts):                                 # the network cable just behind it is no obstacle
            pts = pts[~((pts[:, 0] < -0.3) & (np.hypot(pts[:, 0], pts[:, 1]) < 1.3) & (np.abs(pts[:, 1]) < 0.7))]
        P = [np.c_[pts[:, 0] + w.LIDAR_AHEAD, pts[:, 1]]] if len(pts) else []     # now
        far = []
        keep = list(mem.cells)                       # seen in the last second
        if keep:
            far.append((np.array(keep, float) + 0.5) * mem.cell)
        low = [self.xy(i, j) for (i, j), t in self.cam_cells.items() if now - t < CAM_KEEP]
        if low:                                                                  # low things (camera)
            far.append(np.array(low, float))
        if far:
            q = np.vstack(far) - [cx, cy]
            P.append(np.c_[c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]])
        P = np.vstack(P) if P else np.zeros((0, 2))
        free, wide = [], []
        for dg in DIRS:                              # a strip a bit wider than the robot
            u, v = math.cos(math.radians(dg)), math.sin(math.radians(dg))
            fwd, lat = u * P[:, 0] + v * P[:, 1], -v * P[:, 0] + u * P[:, 1]
            k = np.sort(fwd[(fwd > 0.15) & (np.abs(lat) < HW + 0.17)])
            q = np.sort(fwd[(fwd > 0.15) & (np.abs(lat) < 0.75)])      # 1.5 m wide: no alleys
            wide.append(round(float(min(q[2], FAR + HL) if len(q) > 2 else FAR + HL) - HL, 2))
            free.append(round(float(min(k[2], FAR + HL) if len(k) > 2 else FAR + HL) - HL, 2))
        lane = np.abs(P[:, 1]) < HW + 0.05
        a, b = np.sort(P[lane & (P[:, 0] > HL - 0.05), 0]), np.sort(-P[lane & (P[:, 0] < -HL + 0.05), 0])
        N = P[np.hypot(P[:, 0], P[:, 1]) < 0.8]
        m = 0.06
        ok = ~((np.abs(N[:, 0]) < HL) & (np.abs(N[:, 1]) < HW))
        N, reach = N[ok], []
        was = (np.abs(N[:, 0]) < HL + m) & (np.abs(N[:, 1]) < HW + m)
        for sg in (1, -1):                           # how far it can turn left / right on the spot
            r = 180
            for dg in range(5, 181, 5):
                ca, sa = math.cos(math.radians(sg * dg)), math.sin(math.radians(sg * dg))
                X, Y = ca * N[:, 0] + sa * N[:, 1], -sa * N[:, 0] + ca * N[:, 1]
                g = np.where(was, 0.01, m)           # already very close: must just not touch
                if ((np.abs(X) < HL + g) & (np.abs(Y) < HW + g)).any():
                    r = dg - 5
                    break
            reach.append(r)
        z = P[greet.in_punch_area(P[:, 0] - HL, P[:, 1]) & (P[:, 0] - HL < 0.9)]      # room for boxing
        z = np.unique(np.round(z / 0.05), axis=0)[:150] * 0.05
        out.update(fp=[[round(float(q[0]) - w.LIDAR_AHEAD, 2), round(float(q[1]), 2)] for q in z], free=free, wide=wide, gap=round(float(a[2]) - HL, 2) if len(a) > 2 else 9.0,
                   back=min(out["back"],     # (map: it is blind right behind itself)
                                               round(float(b[1]) - HL, 2) if len(b) > 1 else 9.0),
                   reach_l=reach[0], reach_r=reach[1])
        return out


class Ears:
    """The messages of people_check.py. While it boxes nothing stops it (Ctrl+C and the
    gamepad do): the space was checked before."""

    def __init__(self, people):
        self.inner = people

    def get(self):
        msg = self.inner.get()
        return None if msg is None else dict(msg, far=9.0)


class Boxer(greet.Greeter):
    """greet.py, but it only stops for people the camera is sure of (no stopping
    to check boxes and poles): green in 3 pictures -> turn to where they were, check
    for space, box. While turning it aims at
    the newest position; once it boxes, camera and LiDAR are ignored. It waits COOLDOWN s before it does it again."""

    def spots(self, m):
        ppl, cam = super().spots(m)
        if self.phase is not None:                               # locked on: no need to see them again, but
            if ppl:                                              # if it does, aim at the newest position
                ppl = [q for q in ppl if q[2]]
                if ppl:
                    self.green = (time.time(), ppl)
            return ppl, cam
        if ppl is not None:
            ppl = [q for q in ppl if q[2]]                       # green only
            if ppl:
                self.green = (time.time(), ppl)
            self.frames = (self.__dict__.get("frames", []) + [ppl])[-FRAMES:]
            ppl = [q for q in ppl if len(self.frames) == FRAMES and all(
                any(math.hypot(q[0] - o[0], q[1] - o[1]) < 0.6 for o in f) for f in self.frames)]
        return ppl, cam

    def ahead(self, cx, cy, yaw):
        """Bearing (deg) of a green person up to 3.5 m ahead it has not boxed yet, or None:
        walk to them instead of dodging them."""
        if time.time() - self.__dict__.get("cool", 0.0) < COOLDOWN:
            return None                                          # just an obstacle now
        t, ppl = self.__dict__.get("green", (0.0, []))
        for px, py, _ in ppl if time.time() - t < 1.0 else []:
            b = math.degrees(w.wrap(math.atan2(py - cy, px - cx) - yaw))
            if math.hypot(px - cx, py - cy) < 3.5 and abs(b) < 45 \
                    and not any(math.hypot(px - k[0], py - k[1]) < 1.0 for k in self.known):
                return b
        return None

    def __init__(self, say=print):
        super().__init__(say)
        self.people, self.last5, self.room_t = Ears(self.people), [], None

    def room(self, m):
        """Is there space? 0.75 m to things, 0.55 m to people (green when it locked on),
        0.3 m behind. The middle of 5 measurements, so noise does not cancel it."""
        if self.phase == "SHOW":
            return 9.0                                       # started: nothing stops it any more
        msg = self.people.get()
        if msg is None or "fp" not in msg:
            return 0.0
        c, s = math.cos(m["yaw"]), math.sin(m["yaw"])

        def nearest(pts):                                # -> (nearest thing, nearest human)
            thing = human = 9.0
            for px, py in pts:                           # LiDAR frame; the nose is 0.13 m ahead of it
                wx, wy = m["x"] + c * px - s * py, m["y"] + s * px + c * py
                if any(math.hypot(wx - q[0], wy - q[1]) < 0.45 for q in self.green[1]):
                    human = min(human, px - 0.13)
                else:
                    thing = min(thing, px - 0.13)
            return thing, human
        if msg["t"] != self.room_t:
            self.room_t = msg["t"]
            self.last5 = (self.last5 + [nearest(msg["fp"])])[-5:]
        now = nearest(m.get("fp", []))
        thing = min(now[0], float(np.median([q[0] for q in self.last5])))
        human = min(now[1], float(np.median([q[1] for q in self.last5])))
        if thing >= SPACE and human >= SPACE_HUMAN and self.real_back >= SPACE_BACK:
            return max(greet.ROOM, min(thing, human))    # greet.py: enough
        return min(greet.ROOM - 0.01, thing, human)      # not enough

    def step(self, m, cx, cy, busy):
        now = time.time()
        cooling = now - self.__dict__.get("cool", 0.0) < COOLDOWN
        if self.phase is None and not cooling:
            self.known = []                                      # everybody can be boxed at again
        if self.phase == "ROOM" and self.stuck_turn and abs(math.degrees(w.wrap(math.atan2(
                self.target[1] - cy, self.target[0] - cx) - m["yaw"]))) > 25:
            return self.no_room("no space to turn to them", now, cx, cy)
        if self.phase == "ROOM" and m["back"] < SPACE_BACK and now - self.t0 > 1.5:
            return self.no_room(f"only {max(m['back'], 0):.1f} m behind", now, cx, cy)
        m0, m = m, dict(m, back=m["back"] + (0.25 - SPACE_BACK - 0.05 if self.phase == "ROOM" else 0.0))
        was = self.phase
        if was is not None:
            self.sure_t, self.frames = now, []                   # was green: no second check
        self.real_back = m0["back"]
        out = super().step(m, cx, cy, busy or cooling)
        if was == "BACK" and self.phase is None:
            self.cool = now                                      # finished: people are obstacles for COOLDOWN s
        return out


class Laptop:
    """Is the laptop still there? Looks at the SSH connection this was started from:
    every bit of text sent to the laptop is acknowledged by it, so when nothing has been
    acknowledged for a while the Wi-Fi (or the laptop) is gone. Needs nothing on the laptop."""

    def __init__(self):
        q = os.environ.get("SSH_CONNECTION", "").split()       # laptop address, its port, ours, our port
        self.quiet, self.seen, self.t = 0.0, False, time.time()
        self.start = time.time()           # silence before this does not count (nothing was sent then)
        self.cmd = ["ss", "-tniH", f"( sport = :{q[3]} and dport = :{q[1]} )"] if len(q) == 4 else None
        if self.cmd:
            self.check()
        if self.seen:
            threading.Thread(target=self.run, daemon=True).start()

    def check(self):
        try:
            out = subprocess.run(self.cmd, capture_output=True, text=True, timeout=2).stdout
        except (OSError, subprocess.SubprocessError):
            return
        if "ESTAB" in out:
            k = re.search(r"lastack:(\d+)", out)
            self.seen, self.t = True, time.time()
            self.quiet = min(int(k.group(1)) / 1000.0 if k else 0.0, self.t - self.start)
        elif self.seen:
            self.quiet = 99.0                                  # connection closed

    def run(self):
        while True:
            try:
                if sys.stdout.isatty():
                    os.write(sys.stdout.fileno(), b"\0")       # invisible: something to acknowledge
            except OSError:
                pass
            time.sleep(0.5)
            self.check()

    def lost(self):
        """Seconds without the laptop (0 = fine, or not started over SSH)."""
        return self.quiet + (time.time() - self.t if self.quiet > 1.0 else 0.0) if self.seen else 0.0


class Driver:
    """Walking side, 20 times a second."""

    def __init__(self, a):
        self.v = min(a.speed * FASTER, 0.25)
        self.slow = min(a.slow_speed * FASTER, self.v)
        self.turn = max(a.turn_rate, TURN)
        self.a, self.state = a, "FORWARD"
        self.laptop = Laptop()
        w.say("Laptop watch: " + (f"ON (no connection for {LOST_DOWN:.0f} s: lies down by itself)" if self.laptop.seen
                                  else "OFF (not started over SSH)"))
        self.greeter = _now["greeter"] = Boxer(w.say)
        self.head = None                 # the heading it keeps (world)
        self.meeting = self.last_m = None
        self.came = None                 # (x, y, yaw) where this straight bit of walking began
        self.dir, self.t0, self.picked, self.bad, self.stuck, self.back_xy = 1, 0.0, 0.0, None, None, None

    def open_way(self, m, spot, least=30):
        """Most open direction, degrees from straight ahead (spot: at least that far off)."""
        free, wide = np.array(m["free"]), np.array(m["wide"])
        sc = wide + 0.4 * free - np.abs(DIRS) / (180.0 if spot else 90.0)
        sc[np.abs(DIRS) < least if spot else (np.abs(DIRS) > 90) | (free < 0.6)] = -99
        ok = (np.abs(DIRS) <= 90) & (free >= LOOK_AT + 0.3)
        if not spot and ok.any():        # blocked ahead, free to the side: that side, even if not very wide
            sc[~ok] = -99
        if spot:                         # turn round only if it is really closed in ahead and to both sides
            front = np.abs(DIRS) <= 110
            if (front & (np.abs(DIRS) >= least) & (free >= 1.2)).any():
                sc[~front | (free < 1.2)] = -99
        return float(DIRS[int(np.argmax(sc))])

    def step(self, m, use_cam):
        a, now = self.a, time.time()
        gone = self.laptop.lost()
        if gone > LOST_DOWN:
            return 0.0, 0.0, 0.0, "", "STOPPED: lost the laptop (Wi-Fi?): lying down"
        if gone > LOST_STOP and self.greeter.phase not in ("SHOW", "REST"):
            return 0.0, 0.0, 0.0, "standing: no answer from the laptop (Wi-Fi?)", None
        boxing = self.greeter.phase in ("SHOW", "REST")
        bad = None if w.pose_ok(m) else "pose lost"
        if not bad:
            d, side, src = w.merge(m, use_cam)
            bad = src if d is None else None if m.get("free") else "no map yet"
        if not bad:
            self.last_m = m
        elif boxing:
            m, bad = self.last_m, None                            # boxing needs no sensors: finish it
        if bad:
            self.bad = self.bad or now
            if now - self.bad > a.grace + 2.0:
                return 0.0, 0.0, 0.0, "", f"STOPPED: {bad}"
            return 0.0, 0.0, 0.0, f"waiting: {bad}", None
        self.bad = None
        x, y, yaw, gap, rl, rr = m["x"], m["y"], m["yaw"], m["gap"], m["reach_l"], m["reach_r"]
        if self.head is None:
            self.head = yaw
        # 4. a person: greet.py takes over until it has boxed
        g = self.greeter.step(m, x - w.LIDAR_AHEAD * math.cos(yaw), y - w.LIDAR_AHEAD * math.sin(yaw),
                              busy=self.state == "BACKING")
        if g is not None:
            if self.greeter.phase == "BACK" and self.meeting != "BACK":        # done: walk away from them
                self.head = self.greeter.home = w.wrap(yaw + math.radians(self.open_way(m, True, 70)))
            self.meeting = self.greeter.phase
            self.state, self.stuck = "FORWARD", None
            return g[0], 0.0, g[1], g[2], None
        err = math.degrees(w.wrap(self.head - yaw))
        free = np.array(m["free"])
        way = float(np.interp(err, DIRS, free)) if abs(err) < 170 else 0.0     # free along its heading
        low = src == "camera" and d < 0.65                                     # low thing right in front
        if self.stuck is None or math.hypot(x - self.stuck[0], y - self.stuck[1]) > 0.15 \
                or abs(w.wrap(yaw - self.stuck[2])) > 0.35:
            self.stuck = (x, y, yaw, now)
        elif now - self.stuck[3] > 60.0:
            return 0.0, 0.0, 0.0, "", "STOPPED: boxed in, could not move for 60 s"

        if self.state == "BACKING":
            gone = math.hypot(x - self.back_xy[0], y - self.back_xy[1])
            if gone < 0.3 and m["back"] > 0.12 and now - self.t0 < 6.0:
                return -a.back_speed, 0.0, 0.0, f"BACKING UP to make room, {gone:.2f} m", None
            self.state = "TURNING"

        # 3. too close: turn on the spot to the most open side
        if self.state == "FORWARD" and (gap < TURN_AT or low):
            dg = self.open_way(m, True)
            if low and abs(dg) < 60:
                dg = -60.0 * side if side else math.copysign(60.0, dg)
            self.head, self.dir, self.state = w.wrap(yaw + math.radians(dg)), 1 if dg > 0 else -1, "TURNING"
            err = dg
            w.say(f"SOMETHING {d if low else gap:.1f} m ahead: turning {'left' if dg > 0 else 'right'}")
        if self.state == "TURNING":
            if abs(err) < 8:
                self.state = "FORWARD"
                if gap < TURN_AT + 0.1:
                    self.head = w.wrap(yaw + math.radians(self.open_way(m, True)))
                    self.state = "TURNING"
            else:
                n = err % 360 if self.dir > 0 else -err % 360
                if n > 300:                                                    # just overshot
                    self.dir, n = -self.dir, 360 - n
                room, other = (rl, rr) if self.dir > 0 else (rr, rl)
                if room < min(n, 15):
                    if other >= min(360 - n, 179):                             # free the other way round
                        self.dir = -self.dir
                    elif m["back"] > 0.2 and self.came and abs(w.wrap(yaw - self.came[2])) < 0.4 \
                            and math.hypot(x - self.came[0], y - self.came[1]) > 0.4:
                        # it is blind behind: back up once, over ground it just walked
                        self.state, self.back_xy, self.t0, self.came = "BACKING", (x, y), now, None
                    elif gap > 0.2:
                        return a.back_speed, 0.0, 0.0, "no room to turn: a bit ahead first", None
                    elif other > max(room, 15):
                        self.dir = -self.dir
                    return 0.0, 0.0, 0.0, "standing: waiting for room", None
                return 0.0, 0.0, self.dir * self.turn, f"TURNING to open space, {n:.0f} deg to go", None

        # 2. something ahead: new heading, and keep it
        to = self.greeter.ahead(x - w.LIDAR_AHEAD * math.cos(yaw), y - w.LIDAR_AHEAD * math.sin(yaw), yaw)
        if to is not None:
            self.head, err = w.wrap(yaw + math.radians(to)), to                # a person: go to them
        elif way < LOOK_AT and now - self.picked > (1.0 if way < 0.8 else 2.5):
            dg = self.open_way(m, False)
            if float(np.interp(dg, DIRS, free)) > way + 0.4:
                self.head, self.picked, err = w.wrap(yaw + math.radians(dg)), now, dg

        # 1. walk along the heading
        if self.came is None or abs(w.wrap(yaw - self.came[2])) > 0.4:
            self.came = (x, y, yaw)
        wz = max(-self.turn, min(self.turn, 1.2 * math.radians(err)))
        if (rl if wz > 0 else rr) < 20:
            wz = 0.0                                                           # past the corner first
        close = gap < 0.9 or src == "camera"
        return (self.slow if close else self.v), 0.0, float(wz), \
            f"{'SLOW' if close else 'WALKING'}, {min(gap, FAR):.1f} m free ahead", None


_solid = cam_solid.Solid()


def cam_analyze(depth_mm):
    """Instead of wander.py's: only solid things that stand on the floor (cam_solid.py)."""
    strips, now = _solid.look(depth_mm), time.time()
    _solid.sample(depth_mm, strips)
    best, side = None, 0
    for v, an in zip(strips, w.strip_angles()):
        off = v * math.tan(an) if v is not None else 9.0
        if abs(off) < w.PATH_HALF and (best is None or v < best):
            best, side = v, 1 if off > 0.08 else -1 if off < -0.08 else 0
    if _cam["t"]:
        _cam["every"] = 0.8 * _cam["every"] + 0.2 * min(now - _cam["t"], 1.0)
    _cam.update(n=_cam["n"] + 1, t=now, strips=strips)
    return dict(c_front=best, c_side=side, c_strips=strips)


_loop = w.wander_loop


def wander_loop(a, *rest, **kw):
    """No time limit, unless --minutes is given (then exactly that, also over 30)."""
    a.minutes = float("inf")
    for i, q in enumerate(sys.argv):
        if q.startswith("--minutes"):
            a.minutes = max(0.2, float(q.split("=")[1] if "=" in q else sys.argv[i + 1]))
    if a.minutes == float("inf"):
        w.say("No time limit: it walks until Ctrl+C (or LT + B on the gamepad).")
    return _loop(a, *rest, **kw)


def plug_in():
    w.Explorer, w.Brain, w.cam_analyze = Roamer, Driver, cam_analyze
    w.wander_loop = wander_loop
    w.__file__ = os.path.abspath(__file__)                        # the sensor helper starts this file


Mapper = Roamer
plug_in()
if __name__ == "__main__":
    sys.exit(w.main())
