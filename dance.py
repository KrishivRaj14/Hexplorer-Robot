#!/usr/bin/env python3
"""dance.py - a 5 second dance on the spot: sway, twist and bob, then a bow as
a salute. All six feet stay on the floor and Dobot's controller keeps it balanced.

  bash ~/robot_start.sh --dance          # stand up, dance once, lie down
  bash ~/robot_start.sh --dance --box    # instead: Dobot's boxing (front legs punch)

How: in standing mode (3) the controller tilts the body with the joystick
(manual 6.4.1, example body_twist). This sends the same joystick messages (/joy).
explore.py uses pose_at() when it meets a person.
A salute with one leg up is not possible this way: moving single legs needs
the joint mode, which switches the balancing off.
"""
import math
import signal
import sys
import time

SECONDS = 5.0
SIZE = 0.6                 # how big the moves are (1.0 = joystick all the way)


def _bump(t, a, b, edge=0.35):
    """0 -> 1 -> 0, smooth, between a and b."""
    if t <= a or t >= b:
        return 0.0
    u = min((t - a) / edge, (b - t) / edge, 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * u)


def pose_at(t):
    """Joystick (yaw, height, roll, pitch), each -1..1, t seconds into the dance."""
    w = 2 * math.pi
    yaw = height = roll = pitch = 0.0
    a = _bump(t, 0.0, 2.0)                                   # sway with the hips
    roll += a * math.sin(w * 1.0 * t)
    yaw += 0.6 * a * math.sin(w * 1.0 * t + 1.2)
    b = _bump(t, 1.8, 3.5)                                   # twist and bob
    yaw += b * math.sin(w * 0.9 * (t - 1.8))
    height -= b * (0.5 - 0.5 * math.cos(w * 1.2 * (t - 1.8)))
    c = _bump(t, 3.3, 5.0, 0.45)                             # salute: up tall, then a bow
    pitch += c * math.cos(math.pi * min(max((t - 3.8) / 0.6, 0.0), 1.0))
    return tuple(SIZE * max(-1.0, min(1.0, v)) for v in (yaw, height, roll, pitch))


def joy_msg(Joy, stamp, pose=(0.0, 0.0, 0.0, 0.0), box=False):
    m = Joy()
    m.header.stamp = stamp
    yaw, height, roll, pitch = pose
    # axes: 0 yaw, 1 height, 2 LT, 3 roll, 4 pitch, 5 RT, 6-7 D-pad (LT/RT: 1 = not pressed)
    m.axes = [float(yaw), float(height), 1.0, float(roll), float(pitch), -1.0 if box else 1.0,
              0.0, 1.0 if box else 0.0]
    m.buttons = [0] * 11
    return m


def main():
    import rclpy
    from rclpy.node import Node
    from custom_msg.msg import RobotCommand
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Joy
    from stand_hold import ros_init

    box = "--box" in sys.argv
    ros_init(rclpy)
    node = Node("dance")
    cmd_pub = node.create_publisher(RobotCommand, "/robot_cmd", 10)
    vel_pub = node.create_publisher(Twist, "/vel_cmd", 10)
    joy_pub = node.create_publisher(Joy, "/joy", 1)

    def now():
        return node.get_clock().now().to_msg()

    def send(state):
        c = RobotCommand()
        c.header.stamp = now()
        c.target_state = state
        cmd_pub.publish(c)
        vel_pub.publish(Twist())

    def hold(state, seconds):
        for _ in range(int(seconds * 20)):
            send(state)
            time.sleep(0.05)

    try:
        print("Standing up (about 6 s)... it does not walk. Ctrl+C: lie down.", flush=True)
        for s in (1, 2, 3):
            hold(s, 2.0)
        hold(3, 1.0)
        if box:
            print("BOXING: the front legs punch. Keep away from the front!", flush=True)
            for _ in range(8):                               # RT + D-pad up, pressed for 0.4 s
                joy_pub.publish(joy_msg(Joy, now(), box=True))
                time.sleep(0.05)
            joy_pub.publish(joy_msg(Joy, now()))
            time.sleep(8.0)                                  # it returns to standing by itself
        else:
            print("Dancing!", flush=True)
            t0 = time.time()
            while time.time() - t0 < SECONDS:
                send(3)
                joy_pub.publish(joy_msg(Joy, now(), pose_at(time.time() - t0)))
                time.sleep(0.02)
        joy_pub.publish(joy_msg(Joy, now()))
        hold(3, 1.0)
    except KeyboardInterrupt:
        pass
    finally:
        for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sg, signal.SIG_IGN)
        for _ in range(3):
            joy_pub.publish(joy_msg(Joy, now()))             # joystick back to the middle
        try:
            print("Lying down, then damping mode...", flush=True)
        except Exception:  # noqa
            pass
        hold(3, 1.0)
        hold(1, 2.0)
        hold(0, 2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
