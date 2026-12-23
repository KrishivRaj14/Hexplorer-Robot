#!/usr/bin/env python3
"""cam_sender.py - runs on the JETSON (robot_start.sh copies and starts it).

Sends the RealSense pictures to cam_receiver.py on the mini PC without a queue:
the receiver asks, and gets the NEWEST picture. A slow network gives fewer
pictures, never older ones.  Depth 640x480 (mm), colour 320x240 (BGR).
"""
import socket
import struct
import threading
import time

import numpy as np
import pyrealsense2 as rs

PORT = 45700
new = {"n": 0, "depth": None, "color": None, "t": 0.0}
cond = threading.Condition()


def start_camera():
    for fps in (15, 6, 30):
        try:
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, fps)
            prof = pipe.start(cfg)
            scale = prof.get_device().first_depth_sensor().get_depth_scale()
            print(f"camera started: 640x480, {fps} pictures/s", flush=True)
            return pipe, scale
        except Exception as e:  # noqa
            print(f"camera does not start at {fps}/s: {e}", flush=True)
    raise SystemExit("could not start the camera")


def grab():
    pipe, scale = start_camera()
    misses = 0
    while True:
        try:
            fr = pipe.wait_for_frames(3000)
            misses = 0
        except Exception as e:  # noqa
            misses += 1
            print(f"no picture: {e}", flush=True)
            if misses >= 3:
                try:
                    pipe.stop()
                except Exception:  # noqa
                    pass
                pipe, scale = start_camera()
            continue
        d, c = fr.get_depth_frame(), fr.get_color_frame()
        if not d or not c:
            continue
        depth = np.asanyarray(d.get_data())
        if abs(scale - 0.001) > 1e-6:                       # always millimetres
            depth = np.clip(depth * (scale * 1000.0), 0, 65535).astype(np.uint16)
        color = np.ascontiguousarray(np.asanyarray(c.get_data())[::2, ::2])
        with cond:
            new.update(n=new["n"] + 1, depth=depth.tobytes(), color=color.tobytes(), t=time.time())
            cond.notify_all()


def serve(conn):
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.settimeout(10)
    last = 0
    try:
        while conn.recv(1):                                 # "next, please"
            with cond:
                cond.wait_for(lambda: new["n"] != last, timeout=8)
                if new["n"] == last:
                    return
                last, d, c, t = new["n"], new["depth"], new["color"], new["t"]
            conn.sendall(struct.pack("<4sIIf", b"HXC1", len(d), len(c), time.time() - t) + d + c)
    except OSError:
        pass
    finally:
        conn.close()


def main():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", PORT))
    s.listen(2)

    def accept():
        while True:
            conn, addr = s.accept()
            print("receiver connected:", addr[0], flush=True)
            threading.Thread(target=serve, args=(conn,), daemon=True).start()
    threading.Thread(target=accept, daemon=True).start()
    grab()                                                  # ends the program if the camera is gone


if __name__ == "__main__":
    main()
