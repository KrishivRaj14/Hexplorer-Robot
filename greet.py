"""greet.py - what explore.py does when it meets a person:

  stop on the path -> turn to them -> box -> turn back -> same path again

  * only people within NEAR (2.25 m) and FRONT (75 deg) left or right of straight
    ahead, found by people_check.py (LiDAR + camera)
  * recognised by the camera: go. Only seen by the LiDAR (to the side): turn
    to it first and let the camera look. No human there: carry on, and never
    stop for that thing again.
  * boxing (Dobot's own mode, the front legs punch forward) only if the punching
    area is clear: ROOM (0.7 m) ahead of the nose, 30 deg to each side. Not clear:
    back up (at most BACK_MAX) until it is. Still not: carry on along the path and
    try again for that person from another place.
  * it boxes straight at the person: if they move, it turns after them first
  * something comes into the area while boxing: stop boxing, stand
  * the same person gets one show, not again until they were gone for AGAIN s
"""
import json
import math
import socket
import time

import numpy as np

NEAR = 2.25            # m from the middle of the robot
FRONT = 75.0           # deg to each side of straight ahead; people beside/behind that are ignored
AGAIN = 60.0           # s a person has to be gone before they get another show
ROOM = 0.7             # m that must be clear ahead of the nose for boxing ...
SIDE = math.radians(30)            # ... and this far to each side
BACK_MAX = 0.6         # m it backs up to get that room
BOX_SECONDS = 8.0      # as in dance.py --box; it returns to standing by itself
LOOK = 4.0             # s to let the camera look
TURN = 0.25            # rad/s
PORT = 45690
FLAG = "/tmp/hx_greeting"          # tells the map part to keep the path as it is


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def in_punch_area(ahead, side):
    """ahead: m in front of the nose, side: m from the middle line (arrays).
    The area opens 30 deg from both front corners of the body (both legs punch)."""
    return (ahead > 0.0) & (ahead < 2.0) & (np.abs(side) < 0.235 + 0.05 + ahead * math.tan(SIDE))


class People:
    """Newest message of people_check.py."""

    def __init__(self):
        self.last = None
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(("127.0.0.1", PORT))
            self.sock.setblocking(False)
        except OSError:
            self.sock = None

    def get(self):
        while self.sock is not None:
            try:
                self.last = json.loads(self.sock.recvfrom(8192)[0])
            except (BlockingIOError, ValueError):
                break
        if self.last is None or time.time() - self.last["t"] > 1.0:
            return None
        return self.last


class Greeter:
    def __init__(self, say=print):
        self.people, self.say = People(), say
        self.phase = None
        self.known = []            # [x, y, last seen, "boxed" | "thing" | "later"]  (world)
        self.wait = {}             # LiDAR-only things: first seen
        self.show, self.show_t = None, 0.0         # what it does now ("stand", "box"), since
        self.count = 0

    def spots(self, m):
        """People now, in world coordinates: [(x, y, camera sure?)], camera ok?"""
        msg = self.people.get()
        if msg is None or msg["t"] == getattr(self, "seen_t", None):
            return None, True
        self.seen_t = msg["t"]
        c, s = math.cos(m["yaw"]), math.sin(m["yaw"])
        return [(m["x"] + c * p[0] - s * p[1], m["y"] + s * p[0] + c * p[1], bool(p[2]))
                for p in msg["people"]], msg["cam"]

    def act(self):
        """For the sending loop: ("stand" | "box" | None, seconds into it)."""
        return self.show, time.time() - self.show_t

    def do(self, what):
        self.show, self.show_t = what, time.time()

    def room(self, m):
        """Clear distance ahead in the punching area: map, LiDAR right now, people."""
        msg = self.people.get()
        if msg is None or "front" not in msg:
            return 0.0                                     # cannot tell: not clear
        near = [p[0] - 0.13 for p in msg["people"]         # (nose = 0.13 m ahead of the LiDAR)
                if in_punch_area(p[0] - 0.13, p[1]) or math.hypot(p[0], p[1]) < 0.5]
        return min([m.get("front", 0.0), msg["front"]] + near)

    def step(self, m, cx, cy, busy):
        """Returns None (nothing to do) or (vx, wz, status)."""
        now, yaw = time.time(), m["yaw"]
        spots, self.cam_ok = (lambda r: (r[0], r[1] if r[0] is not None else getattr(self, "cam_ok", True)))(self.spots(m))
        if self.phase in ("SHOW", "REST"):
            spots = None                                   # do not mistake its own punching legs for people
        if spots is not None:
            for k in self.known:                           # follow the ones it knows
                near = [p for p in spots if math.hypot(p[0] - k[0], p[1] - k[1]) < (1.0 if k[3] != "thing" else 0.6)]
                if near:
                    q = min(near, key=lambda p: math.hypot(p[0] - k[0], p[1] - k[1]))
                    if k[3] != "thing":
                        k[0], k[1] = q[0], q[1]
                    k[2] = now
            self.known = [k for k in self.known if k[3] == "thing" or now - k[2] < AGAIN]
            # no room last time: try again once it is 1 m further on
            self.known = [k for k in self.known if k[3] != "later" or math.hypot(cx - k[4], cy - k[5]) < 1.0]
        if self.phase is None:
            if busy or not spots:
                return None
            new = [p for p in spots if math.hypot(p[0] - cx, p[1] - cy) <= NEAR and abs(math.degrees(wrap(
                math.atan2(p[1] - cy, p[0] - cx) - yaw))) <= FRONT and not any(
                math.hypot(p[0] - k[0], p[1] - k[1]) < (1.0 if k[3] != "thing" else 0.6) for k in self.known)]
            sure = [p for p in new if p[2]]
            if not sure:                                   # LiDAR only: must stay for 1 s
                keep = {}
                for p in new:
                    old = [t for q, t in self.wait.items() if math.hypot(p[0] - q[0], p[1] - q[1]) < 0.4]
                    keep[(p[0], p[1])] = min(old) if old else now
                self.wait = keep
                new = [p for p in new if now - keep[(p[0], p[1])] >= 1.0]
            pick = sure or new
            if not pick:
                return None
            p = min(pick, key=lambda p: math.hypot(p[0] - cx, p[1] - cy))
            self.target, self.sure_t, self.seen = [p[0], p[1]], now if p[2] else None, now
            self.home, self.t0, self.dir = yaw, now, None
            self.meet_t, self.from_xy, self.stuck_turn = now, None, False
            self.wait, self.phase = {}, "TURN"
            self.say(f"PERSON{'' if p[2] else '?'} {math.hypot(p[0] - cx, p[1] - cy):.1f} m away: "
                     f"stopping and turning to them")
        elif spots and self.phase in ("TURN", "LOOK", "ROOM"):     # they may move
            near = [p for p in spots if math.hypot(p[0] - self.target[0], p[1] - self.target[1]) < 0.9]
            if near:
                q = min(near, key=lambda p: (not p[2], math.hypot(p[0] - self.target[0], p[1] - self.target[1])))
                self.target, self.seen = [q[0], q[1]], now
                if q[2]:
                    self.sure_t = now
        try:
            with open(FLAG, "w") as fh:
                fh.write(f"{now} {'box' if self.phase in ('SHOW', 'REST') else 'meet'}")
        except OSError:
            pass

        if self.phase in ("TURN", "BACK"):
            goal = self.home if self.phase == "BACK" else math.atan2(self.target[1] - cy, self.target[0] - cx)
            err = wrap(goal - yaw)
            rl, rr = m.get("reach_l", 180.0), m.get("reach_r", 180.0)
            if self.dir is None:
                deg = math.degrees(err)
                self.dir = 1 if deg > 0 else -1
                room, other = (rl, rr) if deg > 0 else (rr, rl)
                if room < abs(deg) and other >= 360 - abs(deg):
                    self.dir = -self.dir                   # only free the other way round
            left = math.degrees(err) * self.dir
            if left < -60:
                left += 360
            blocked = (rl if self.dir > 0 else rr) < 5 and left > 8
            if left <= (6 if self.phase == "BACK" else 4) or blocked or now - self.t0 > 45.0:
                self.t0, self.dir, self.stuck_turn = now, None, blocked
                if self.phase == "BACK":
                    self.phase = None
                    self.say("Back on the path")
                    return 0.0, 0.0, ""
                self.phase = "LOOK"
                return 0.0, 0.0, "facing them"
            wz = self.dir * (TURN if left > 25 else 0.15)
            return 0.0, wz, f"{'TURNING TO THE PERSON' if self.phase == 'TURN' else 'TURNING BACK'}, {left:.0f} deg to go"

        if self.phase == "LOOK":
            if self.sure_t is not None and now - self.sure_t < 2.0 and now - self.t0 > 0.5:
                go = True
            elif now - self.t0 < LOOK:
                return 0.0, 0.0, "looking: is that a human?"
            else:                                          # the camera cannot tell (dark, off): trust the LiDAR
                go = not self.cam_ok and now - self.seen < 1.5
            self.known = [k for k in self.known if math.hypot(k[0] - self.target[0], k[1] - self.target[1]) > 0.9
                          or k[3] == "thing"]
            self.known.append([self.target[0], self.target[1], now, "boxed" if go or self.sure_t else "thing"])
            self.t0 = now
            if go:
                self.count += 1
                self.phase, self.clear_t = "ROOM", None
                self.from_xy = self.from_xy or (cx, cy)
                self.say("HUMAN: checking that there is room to box")
                return 0.0, 0.0, ""
            self.phase = "BACK"
            self.say("They left: carrying on" if self.sure_t else "Not a human: carrying on")
            return 0.0, 0.0, ""

        if self.phase == "ROOM":                           # 0.7 m ahead, 30 deg to each side
            off = math.degrees(wrap(math.atan2(self.target[1] - cy, self.target[0] - cx) - yaw))
            if abs(off) > 10 and now - self.meet_t < 45.0 and not self.stuck_turn:
                self.phase, self.t0, self.dir = "TURN", now, None          # they moved: face them again
                return 0.0, 0.0, "they moved: turning after them"
            free = self.room(m)
            backed = math.hypot(cx - self.from_xy[0], cy - self.from_xy[1])
            if free >= ROOM:
                self.clear_t = self.clear_t or now
                if now - self.clear_t >= 1.0:              # clear for a whole second
                    return self.start(f"{min(free, 9):.1f} m clear ahead: BOXING!", now)
                return 0.0, 0.0, f"{min(free, 9):.1f} m clear ahead, making sure"
            self.clear_t = None
            if backed < BACK_MAX and m.get("back", 0.0) > 0.25 and now - self.t0 < 20.0:
                return -0.08, 0.0, f"only {max(free, 0):.1f} m clear ahead: backing up"
            if now - self.t0 < 3.0:
                return 0.0, 0.0, f"only {max(free, 0):.1f} m clear ahead, waiting"
            return self.no_room(f"only {max(free, 0):.1f} m clear ahead", now, cx, cy)

        if self.phase == "SHOW":
            t = now - self.t0
            if t < 1.5:
                return 0.0, 0.0, "standing still first"    # from walking to standing mode
            if self.show == "stand":
                if self.room(m) < ROOM:                    # last look before the first punch
                    return self.no_room("something came into the way", now, cx, cy)
                self.do("box")
            msg = self.people.get()
            if self.show == "box" and now - self.show_t > 0.7 and msg and msg["t"] != self.far_t:
                self.far_t = msg["t"]
                self.far_n = self.far_n + 1 if msg.get("far", 9.0) < ROOM else 0
                if self.far_n >= 2:
                    self.say("something came too close: stopping the boxing")
                    self.phase, self.t0 = "REST", now
                    self.do("stand")
                    return 0.0, 0.0, "standing"
            if now - self.show_t < BOX_SECONDS:
                return 0.0, 0.0, "BOXING"
            self.phase, self.t0 = "REST", now
            self.do("stand")
            return 0.0, 0.0, "standing"

        # REST: stand 1.5 s in standing mode, then turn back
        if now - self.t0 < 1.5:
            return 0.0, 0.0, "standing"
        self.do(None)
        self.phase, self.t0, self.dir = "BACK", now, None
        return 0.0, 0.0, "turning back"

    def no_room(self, why, now, cx, cy):
        self.say(f"{why}: no boxing here, carrying on (tries again further on)")
        self.known[-1][3:] = ["later", cx, cy]
        self.do(None)
        self.phase, self.t0, self.dir = "BACK", now, None
        return 0.0, 0.0, ""

    def start(self, why, now):
        self.say(why)
        self.phase, self.t0 = "SHOW", now
        self.far_t, self.far_n = None, 0
        self.do("stand")
        return 0.0, 0.0, "standing still first"
