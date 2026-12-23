#!/usr/bin/env python3
"""cam_receiver.py - runs on the MINI PC (robot_start.sh starts it).

Asks cam_sender.py on the Jetson for the newest picture, again and again (at
most 10 a second), and publishes the same ROS topics as the old receiver:
/camera/depth/image_raw (16UC1, mm) and /camera/color/image_raw (bgr8).
Prints pictures per second and how old they are.
"""
import socket
import struct
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

HOST, PORT = (sys.argv[1] if len(sys.argv) > 1 else "192.168.1.20"), 45700


def read(sock, n):
    buf = bytearray(n)
    v, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(v[got:])
        if not k:
            raise OSError("connection closed")
        got += k
    return bytes(buf)


def image(node, h, w, enc, step, data):
    m = Image()
    m.header.stamp = node.get_clock().now().to_msg()
    m.header.frame_id = "camera"
    m.height, m.width, m.encoding, m.step, m.is_bigendian = h, w, enc, step, 0
    m.data = data
    return m


def main():
    rclpy.init()
    node = Node("cam_receiver")
    pub_d = node.create_publisher(Image, "/camera/depth/image_raw", 1)
    pub_c = node.create_publisher(Image, "/camera/color/image_raw", 1)
    n, ages, t_print = 0, [], time.time()
    while True:
        try:
            with socket.create_connection((HOST, PORT), timeout=3) as s:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(10)
                print(f"connected to the Jetson camera at {HOST}", flush=True)
                while True:
                    t0 = time.time()
                    s.sendall(b"n")
                    magic, ld, lc, waited = struct.unpack("<4sIIf", read(s, 16))
                    if magic != b"HXC1":
                        raise OSError("wrong data")
                    t1 = time.time()
                    depth, color = read(s, ld), read(s, lc)
                    pub_d.publish(image(node, 480, 640, "16UC1", 1280, depth))
                    if n % 2 == 0:
                        c = np.frombuffer(color, np.uint8).reshape(240, 320, 3)
                        c = np.repeat(np.repeat(c, 2, 0), 2, 1)          # same size as before
                        pub_c.publish(image(node, 480, 640, "bgr8", 1920, c.tobytes()))
                    n += 1
                    ages.append(waited + time.time() - t1)
                    if time.time() - t_print > 5:
                        print(f"{len(ages) / (time.time() - t_print):.1f} pictures/s, "
                              f"{1000 * sum(ages) / len(ages):.0f} ms old on arrival", flush=True)
                        ages, t_print = [], time.time()
                    time.sleep(max(0.0, 0.1 - (time.time() - t0)))
        except OSError as e:
            print(f"camera connection: {e}; trying again", flush=True)
            time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
