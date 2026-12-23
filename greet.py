"""greet.py - what explore.py does when it meets a person:

  stop on the path -> turn to them -> dance 5 s -> turn back -> same path again

  * only people within NEAR (2.25 m), found by people_check.py (LiDAR + camera)
  * recognised by the camera: go. Only seen by the LiDAR (beside, behind): turn
    to it first and let the camera look. No human there: carry on, and never
    stop for that thing again.
  * the same person gets one dance, not again until they were gone for AGAIN s
"""
import json
import math
import socket
import time

import dance

NEAR = 2.25            # m from the middle of the robot
AGAIN = 60.0           # s a person has to be gone before they get another dance
LOOK = 4.0             # s to let the camera look
TURN = 0.25            # rad/s
PORT = 45690
FLAG = "/tmp/hx_greeting"          # tells the map part to keep the path as it is


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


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
        self.known = []            # [x, y, last seen, "danced" | "thing"]  (world)
        self.wait = {}             # LiDAR-only things: first seen
        self.dance_t = None        # start of the dance, while dancing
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

    def step(self, m, cx, cy, busy):
        """Returns None (nothing to do) or (wz, status)."""
        now, yaw = time.time(), m["yaw"]
        spots, self.cam_ok = (lambda r: (r[0], r[1] if r[0] is not None else getattr(self, "cam_ok", True)))(self.spots(m))
        if spots is not None:
            for k in self.known:                           # follow the ones it knows
                near = [p for p in spots if math.hypot(p[0] - k[0], p[1] - k[1]) < (1.0 if k[3] == "danced" else 0.6)]
                if near:
                    q = min(near, key=lambda p: math.hypot(p[0] - k[0], p[1] - k[1]))
                    if k[3] == "danced":
                        k[0], k[1] = q[0], q[1]
                    k[2] = now
            self.known = [k for k in self.known if k[3] == "thing" or now - k[2] < AGAIN]
        if self.phase is None:
            if busy or not spots:
                return None
            new = [p for p in spots if math.hypot(p[0] - cx, p[1] - cy) <= NEAR and not any(
                math.hypot(p[0] - k[0], p[1] - k[1]) < (1.0 if k[3] == "danced" else 0.6) for k in self.known)]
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
            self.wait, self.phase = {}, "TURN"
            self.say(f"PERSON{'' if p[2] else '?'} {math.hypot(p[0] - cx, p[1] - cy):.1f} m away: "
                     f"stopping and turning to them")
        elif spots and self.phase in ("TURN", "LOOK"):     # they may move
            near = [p for p in spots if math.hypot(p[0] - self.target[0], p[1] - self.target[1]) < 0.9]
            if near:
                q = min(near, key=lambda p: (not p[2], math.hypot(p[0] - self.target[0], p[1] - self.target[1])))
                self.target, self.seen = [q[0], q[1]], now
                if q[2]:
                    self.sure_t = now
        try:
            with open(FLAG, "w") as fh:
                fh.write(str(now))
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
            if left <= 6 or blocked or now - self.t0 > 45.0:
                self.t0, self.dir = now, None
                if self.phase == "BACK":
                    self.phase = None
                    self.say("Back on the path")
                    return 0.0, ""
                self.phase = "LOOK"
                return 0.0, "facing them"
            wz = self.dir * (TURN if left > 25 else 0.15)
            return wz, f"{'TURNING TO THE PERSON' if self.phase == 'TURN' else 'TURNING BACK'}, {left:.0f} deg to go"

        if self.phase == "LOOK":
            if self.sure_t is not None and now - self.sure_t < 2.0 and now - self.t0 > 0.5:
                go = True
            elif now - self.t0 < LOOK:
                return 0.0, "looking: is that a human?"
            else:                                          # the camera cannot tell (dark, off): trust the LiDAR
                go = not self.cam_ok and now - self.seen < 1.5
            self.known.append([self.target[0], self.target[1], now, "danced" if go or self.sure_t else "thing"])
            self.t0 = now
            if go:
                self.count += 1
                self.phase, self.dance_t = "DANCE", now + 0.7        # 0.7 s to stand still first
                self.say("HUMAN: dancing!")
                return 0.0, ""
            self.phase = "BACK"
            self.say("They left: carrying on" if self.sure_t else "Not a human: carrying on")
            return 0.0, ""

        # DANCE (explore.py sends the moves while dance_t is set)
        if now - self.dance_t < dance.SECONDS + 0.5:
            return 0.0, "DANCING"
        self.phase, self.dance_t, self.t0, self.dir = "BACK", None, now, None
        return 0.0, "turning back"
