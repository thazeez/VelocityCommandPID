#!/usr/bin/env python3
"""
BODY-FRAME GOTO WITH:
  - OptiTrack pose present: PID -> /cmd_vel (BODY)
  - OptiTrack pose missing: constant velocity -> /cmd_vel (BODY)
Stops when within tolerance of desired BODY displacement.

Architecture:
  Terminal 1: your existing relay node consumes /cmd_vel and sends PX4 setpoints
  Terminal 2: this node publishes /cmd_vel only (NO OFFBOARD, NO ARM, NO TAKEOFF)

Frames:
  /cmd_vel interpreted as BODY frame:
    x = forward (m/s), y = right (m/s), z = down (m/s)

OptiTrack:
  Subscribes PoseStamped (default /drone/pose).
  We only use position; yaw comes from PX4 VehicleOdometry for BODY frame alignment.
  OptiTrack pose assumed ENU by default; we can convert ENU->NED to compare with PX4 local.
  Then we rotate WORLD error into BODY error (using yaw0 latched at start) to generate BODY velocity commands.

Fallback:
  If OptiTrack pose is stale/missing: use PX4 odom displacement (like your working script) and constant speeds.
"""
##how to run this 
#in terninal one run: python3 offboard_vel_relay_body2.py cmd-timeout 0.3 offboard-prestream 0.8

#in terminal two run : python3 body_goto_pid_or_const_from_optitrack.py --x 2.0 --y 2.0 --z 0.0 --vx-const 0.1 --vy-const 0.1 --vz-const 0.0 --vmax-xy 0.1 --vmax-z 0.0 --tol 0.10



import math
import argparse

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from geometry_msgs.msg import Twist, PoseStamped
from px4_msgs.msg import VehicleOdometry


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


def sign(x):
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    return 0.0


class PID:
    def __init__(self, kp, ki, kd, i_limit):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.i_limit = abs(float(i_limit))
        self.integ = 0.0
        self.prev_e = 0.0

    def reset(self):
        self.integ = 0.0
        self.prev_e = 0.0

    def step(self, e, dt):
        self.integ += e * dt
        self.integ = clamp(self.integ, -self.i_limit, self.i_limit)
        de = (e - self.prev_e) / dt if dt > 1e-6 else 0.0
        self.prev_e = e
        return self.kp * e + self.ki * self.integ + self.kd * de


class BodyGotoPIDOrConst(Node):
    def __init__(self, args):
        super().__init__("body_goto_pid_or_const")

        # Desired displacement in BODY frame (meters)
        self.tx = float(args.x)
        self.ty = float(args.y)
        self.tz = float(args.z)

        # Constant fallback speeds (m/s)
        self.vx_const = abs(float(args.vx_const))
        self.vy_const = abs(float(args.vy_const))
        self.vz_const = abs(float(args.vz_const))

        # PID limits (output clamps)
        self.vmax_xy = abs(float(args.vmax_xy))
        self.vmax_z  = abs(float(args.vmax_z))

        self.tol = abs(float(args.tol))
        self.hz = float(args.hz)
        self.dt = 1.0 / self.hz

        # OptiTrack
        self.pose_topic = args.pose_topic
        self.pose_timeout = float(args.pose_timeout)
        self.enu_to_ned = bool(args.enu_to_ned)

        # State
        self.have_odom = False
        self.latched = False

        self.x0 = self.y0 = self.z0 = 0.0
        self.yaw0 = 0.0

        self.x = self.y = self.z = 0.0
        self.yaw = 0.0

        # OptiTrack pose (mapped into NED-like local coords if enu_to_ned=True)
        self.have_pose = False
        self.last_pose_t = None
        self.px = self.py = self.pz = 0.0
        self.px0 = self.py0 = self.pz0 = 0.0  # latched pose origin

        # PID controllers operate on BODY displacement error (meters) -> BODY velocity (m/s)
        self.pid_x = PID(args.kp_xy, args.ki_xy, args.kd_xy, args.i_limit_xy)
        self.pid_y = PID(args.kp_xy, args.ki_xy, args.kd_xy, args.i_limit_xy)
        self.pid_z = PID(args.kp_z,  args.ki_z,  args.kd_z,  args.i_limit_z)

        # Pub/Sub
        self.pub_cmdvel = self.create_publisher(Twist, "/cmd_vel", qos_cmd())

        self.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", self.odom_cb, qos_px4())
        self.create_subscription(PoseStamped, self.pose_topic, self.pose_cb, 10)

        self.timer = self.create_timer(self.dt, self.loop)

        self.t0 = self.get_clock().now()

        self.get_logger().info(
            "BODY goal: x={:.2f}, y={:.2f}, z={:.2f} | tol={:.2f}".format(self.tx, self.ty, self.tz, self.tol)
        )
        self.get_logger().info(
            "Fallback const speeds: vx={:.2f}, vy={:.2f}, vz={:.2f}".format(self.vx_const, self.vy_const, self.vz_const)
        )
        self.get_logger().info(
            "PID output clamps: vmax_xy={:.2f}, vmax_z={:.2f}".format(self.vmax_xy, self.vmax_z)
        )
        self.get_logger().info(
            "OptiTrack: topic={} timeout={:.2f}s ENU->NED={}".format(self.pose_topic, self.pose_timeout, self.enu_to_ned)
        )
        self.get_logger().info("Run this alongside your relay node. This node publishes /cmd_vel only.")

    def now_s(self):
        return (self.get_clock().now() - self.t0).nanoseconds * 1e-9

    def pose_fresh(self):
        if self.last_pose_t is None:
            return False
        return (self.now_s() - self.last_pose_t) <= self.pose_timeout

    def odom_cb(self, m: VehicleOdometry):
        self.x = m.position[0]
        self.y = m.position[1]
        self.z = m.position[2]

        # yaw from quaternion
        w, xq, yq, zq = m.q
        s = 2.0 * (w * zq + xq * yq)
        c = 1.0 - 2.0 * (yq * yq + zq * zq)
        self.yaw = math.atan2(s, c)

        self.have_odom = True

    def pose_cb(self, msg: PoseStamped):
        # OptiTrack PoseStamped
        px = float(msg.pose.position.x)
        py = float(msg.pose.position.y)
        pz = float(msg.pose.position.z)

        if self.enu_to_ned:
            # N = ENU.y, E = ENU.x, D = -ENU.z
            self.px = py
            self.py = px
            self.pz = -pz
        else:
            self.px = px
            self.py = py
            self.pz = pz

        self.have_pose = True
        self.last_pose_t = self.now_s()

    def latch_origins(self):
        # PX4 odom latch (used for fallback displacement measurement)
        self.x0, self.y0, self.z0 = self.x, self.y, self.z
        self.yaw0 = self.yaw

        # OptiTrack latch (used when pose is available)
        self.px0, self.py0, self.pz0 = self.px, self.py, self.pz

        self.latched = True
        self.get_logger().info(
            "Latched start: odom=({:.2f},{:.2f},{:.2f}) yaw0={:.1f}deg | opti=({:.2f},{:.2f},{:.2f})".format(
                self.x0, self.y0, self.z0, math.degrees(self.yaw0), self.px0, self.py0, self.pz0
            )
        )

    def world_disp_to_body(self, dx, dy, dz, yaw_ref):
        # Convert world displacement into BODY displacement using yaw_ref
        cy, sy = math.cos(yaw_ref), math.sin(yaw_ref)
        bx =  cy * dx + sy * dy
        by = -sy * dx + cy * dy
        bz =  dz
        return bx, by, bz

    def publish_cmdvel(self, vx, vy, vz):
        cmd = Twist()
        cmd.linear.x = float(vx)
        cmd.linear.y = float(vy)
        cmd.linear.z = float(vz)
        self.pub_cmdvel.publish(cmd)

    def loop(self):
        if not self.have_odom:
            return

        # Latch once we have odom, and also latch opti if available (otherwise zeros until opti arrives)
        if not self.latched:
            # if optitrack isn't present yet, px/py/pz will be zeros; that is OK for now
            self.latch_origins()

        opti_ok = self.have_pose and self.pose_fresh()

        # Compute BODY displacement based on source
        if opti_ok:
            # displacement in world/local (from OptiTrack)
            dx = self.px - self.px0
            dy = self.py - self.py0
            dz = self.pz - self.pz0

            bx, by, bz = self.world_disp_to_body(dx, dy, dz, self.yaw0)

            ex = self.tx - bx
            ey = self.ty - by
            ez = self.tz - bz

            # PID in BODY frame (meters -> m/s)
            vx = self.pid_x.step(ex, self.dt)
            vy = self.pid_y.step(ey, self.dt)
            vz = self.pid_z.step(ez, self.dt)

            # Clamp PID outputs
            vx = clamp(vx, -self.vmax_xy, self.vmax_xy)
            vy = clamp(vy, -self.vmax_xy, self.vmax_xy)
            vz = clamp(vz, -self.vmax_z,  self.vmax_z)

        else:
            # OptiTrack missing -> fallback uses PX4 odom displacement (like your working script)
            dx = self.x - self.x0
            dy = self.y - self.y0
            dz = self.z - self.z0

            bx, by, bz = self.world_disp_to_body(dx, dy, dz, self.yaw0)

            ex = self.tx - bx
            ey = self.ty - by
            ez = self.tz - bz

            # Reset PID so it doesn't jump when OptiTrack returns
            self.pid_x.reset()
            self.pid_y.reset()
            self.pid_z.reset()

            # Constant velocity toward target
            vx = sign(ex) * self.vx_const if abs(ex) >= self.tol else 0.0
            vy = sign(ey) * self.vy_const if abs(ey) >= self.tol else 0.0
            vz = sign(ez) * self.vz_const if abs(ez) >= self.tol else 0.0

            # Also clamp fallback outputs (extra safety)
            vx = clamp(vx, -self.vmax_xy, self.vmax_xy)
            vy = clamp(vy, -self.vmax_xy, self.vmax_xy)
            vz = clamp(vz, -self.vmax_z,  self.vmax_z)

        done = (abs(ex) < self.tol and abs(ey) < self.tol and abs(ez) < self.tol)
        if done:
            self.publish_cmdvel(0.0, 0.0, 0.0)
        else:
            self.publish_cmdvel(vx, vy, vz)


def main():
    p = argparse.ArgumentParser()

    # desired BODY displacement
    p.add_argument("--x", type=float, required=True)
    p.add_argument("--y", type=float, required=True)
    p.add_argument("--z", type=float, required=True)

    # fallback constant speeds
    p.add_argument("--vx-const", type=float, default=0.2)
    p.add_argument("--vy-const", type=float, default=0.2)
    p.add_argument("--vz-const", type=float, default=0.0)

    # output clamps
    p.add_argument("--vmax-xy", type=float, default=0.2)
    p.add_argument("--vmax-z", type=float, default=0.1)

    p.add_argument("--tol", type=float, default=0.05)
    p.add_argument("--hz", type=float, default=30.0)

    # OptiTrack pose
    p.add_argument("--pose-topic", default="/drone/pose")
    p.add_argument("--pose-timeout", type=float, default=0.2)
    p.add_argument("--enu-to-ned", action="store_true", default=True)
    p.add_argument("--no-enu-to-ned", dest="enu_to_ned", action="store_false")

    # PID gains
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
    node = BodyGotoPIDOrConst(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
