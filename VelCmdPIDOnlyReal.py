#!/usr/bin/env python3
"""
BODY-FRAME PID GOTO USING OPTITRACK (PID ONLY)

- OptiTrack pose defines WORLD position
- Error computed in WORLD frame
- Error rotated into BODY frame using initial yaw
- PID outputs BODY-frame velocity -> /cmd_vel

NO FALLBACK
NO OFFBOARD
NO ARM
NO TAKEOFF

Run together with your existing BODY->PX4 relay.
"""

#in terminal 1, run the offboard relay : python3 offboard_vel_relay_body2.py --cmd-timeout 0.3 --offboard-prestream 0.8
# in terminal 2, run filename.py -- x 2.0 --y 2.0 --z 0.0 --vmax-xy 0.1 --vmax-z 0.0

import math
import argparse

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from geometry_msgs.msg import Twist, PoseStamped
from px4_msgs.msg import VehicleOdometry


# ---------------- QoS ----------------
def qos_px4():
    q = QoSProfile(depth=10)
    q.reliability = ReliabilityPolicy.BEST_EFFORT
    q.durability = DurabilityPolicy.VOLATILE
    return q


def qos_cmd():
    q = QoSProfile(depth=10)
    q.reliability = ReliabilityPolicy.RELIABLE
    q.durability = DurabilityPolicy.VOLATILE
    return q


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


# ---------------- PID ----------------
class PID:
    def __init__(self, kp, ki, kd, i_limit):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.i_limit = abs(i_limit)
        self.i = 0.0
        self.prev_e = 0.0

    def reset(self):
        self.i = 0.0
        self.prev_e = 0.0

    def step(self, e, dt):
        self.i += e * dt
        self.i = clamp(self.i, -self.i_limit, self.i_limit)
        de = (e - self.prev_e) / dt if dt > 1e-6 else 0.0
        self.prev_e = e
        return self.kp * e + self.ki * self.i + self.kd * de


# ---------------- Node ----------------
class BodyGotoPID(Node):
    def __init__(self, args):
        super().__init__("body_goto_pid_from_optitrack")

        # Desired BODY displacement
        self.tx = args.x
        self.ty = args.y
        self.tz = args.z

        self.tol = abs(args.tol)
        self.hz = args.hz
        self.dt = 1.0 / self.hz

        # Velocity limits
        self.vmax_xy = abs(args.vmax_xy)
        self.vmax_z  = abs(args.vmax_z)

        # PID controllers (BODY displacement -> BODY velocity)
        self.pid_x = PID(args.kp_xy, args.ki_xy, args.kd_xy, args.i_limit_xy)
        self.pid_y = PID(args.kp_xy, args.ki_xy, args.kd_xy, args.i_limit_xy)
        self.pid_z = PID(args.kp_z,  args.ki_z,  args.kd_z,  args.i_limit_z)

        # State
        self.have_pose = False
        self.have_odom = False
        self.latched = False

        self.px = self.py = self.pz = 0.0
        self.px0 = self.py0 = self.pz0 = 0.0

        self.yaw = 0.0
        self.yaw0 = 0.0

        # Pub/Sub
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", qos_cmd())

        self.create_subscription(
            PoseStamped,
            args.pose_topic,
            self.pose_cb,
            10
        )

        self.create_subscription(
            VehicleOdometry,
            "/fmu/out/vehicle_odometry",
            self.odom_cb,
            qos_px4()
        )

        self.timer = self.create_timer(self.dt, self.loop)

        self.get_logger().info("=== BODY PID FROM OPTITRACK ===")
        self.get_logger().info(
            f"Target BODY displacement: x={self.tx:.2f}, y={self.ty:.2f}, z={self.tz:.2f}"
        )
        self.get_logger().info(
            f"Velocity limits: vmax_xy={self.vmax_xy:.2f}, vmax_z={self.vmax_z:.2f}"
        )

    # -------- Callbacks --------
    def pose_cb(self, msg: PoseStamped):
        # Assume OptiTrack ENU -> convert to NED-like local
        # N = y, E = x, D = -z
        self.px = msg.pose.position.y
        self.py = msg.pose.position.x
        self.pz = -msg.pose.position.z
        self.have_pose = True

    def odom_cb(self, m: VehicleOdometry):
        w, xq, yq, zq = m.q
        s = 2.0 * (w * zq + xq * yq)
        c = 1.0 - 2.0 * (yq * yq + zq * zq)
        self.yaw = math.atan2(s, c)
        self.have_odom = True

    # -------- Helpers --------
    def world_to_body(self, dx, dy, dz):
        cy, sy = math.cos(self.yaw0), math.sin(self.yaw0)
        bx =  cy * dx + sy * dy
        by = -sy * dx + cy * dy
        bz =  dz
        return bx, by, bz

    # -------- Control Loop --------
    def loop(self):
        if not (self.have_pose and self.have_odom):
            return

        if not self.latched:
            self.px0, self.py0, self.pz0 = self.px, self.py, self.pz
            self.yaw0 = self.yaw
            self.latched = True
            self.get_logger().info(
                f"Latched start: opti=({self.px0:.2f},{self.py0:.2f},{self.pz0:.2f}), "
                f"yaw0={math.degrees(self.yaw0):.1f} deg"
            )

        # WORLD displacement
        dx = self.px - self.px0
        dy = self.py - self.py0
        dz = self.pz - self.pz0

        # Convert to BODY displacement
        bx, by, bz = self.world_to_body(dx, dy, dz)

        # BODY error
        ex = self.tx - bx
        ey = self.ty - by
        ez = self.tz - bz

        if abs(ex) < self.tol and abs(ey) < self.tol and abs(ez) < self.tol:
            self.pub_cmd.publish(Twist())
            return

        # PID -> BODY velocity
        vx = clamp(self.pid_x.step(ex, self.dt), -self.vmax_xy, self.vmax_xy)
        vy = clamp(self.pid_y.step(ey, self.dt), -self.vmax_xy, self.vmax_xy)
        vz = clamp(self.pid_z.step(ez, self.dt), -self.vmax_z,  self.vmax_z)

        cmd = Twist()
        cmd.linear.x = vx
        cmd.linear.y = vy
        cmd.linear.z = vz
        self.pub_cmd.publish(cmd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--x", type=float, required=True)
    p.add_argument("--y", type=float, required=True)
    p.add_argument("--z", type=float, required=True)

    p.add_argument("--vmax-xy", type=float, default=0.2)
    p.add_argument("--vmax-z", type=float, default=0.0)
    p.add_argument("--tol", type=float, default=0.05)
    p.add_argument("--hz", type=float, default=30.0)

    p.add_argument("--pose-topic", default="/drone/pose")

    p.add_argument("--kp-xy", type=float, default=0.6)
    p.add_argument("--ki-xy", type=float, default=0.0)
    p.add_argument("--kd-xy", type=float, default=0.1)
    p.add_argument("--i-limit-xy", type=float, default=0.5)

    p.add_argument("--kp-z", type=float, default=0.4)
    p.add_argument("--ki-z", type=float, default=0.0)
    p.add_argument("--kd-z", type=float, default=0.1)
    p.add_argument("--i-limit-z", type=float, default=0.5)

    args = p.parse_args()

    rclpy.init()
    node = BodyGotoPID(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
