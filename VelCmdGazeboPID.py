#!/usr/bin/env python3
"""
mocap_or_odom_pid_pos2vel_offboard.py

WORKS *NOW* in Gazebo/HITL because it can run even without OptiTrack:
- If you have OptiTrack later: set --use-mocap and point --mocap-topic to your NatNet pose topic.
- If you don't have OptiTrack now: leave --use-mocap false (default) and it uses PX4 VehicleOdometry position.

What it does:
- Latches an origin (start position) = (0,0,0)
- Defines goal = origin + (dx, dy, dz) in NED meters (dz positive = DOWN; use negative dz to go UP)
- Computes error (goal - measured) and outputs velocity (world/NED) using PID
- Publishes OffboardControlMode + TrajectorySetpoint.velocity continuously
- Arms + enters Offboard after prestream (only if you pass --arm and --offboard)

SAFETY:
- By default it will NOT arm and will NOT switch to offboard.
  For Gazebo/HITL, run with:  --arm --offboard
"""

import math
import argparse
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleOdometry

# Optional mocap message types
try:
    from geometry_msgs.msg import PoseStamped
except Exception:
    PoseStamped = None

try:
    from nav_msgs.msg import Odometry as NavOdometry
except Exception:
    NavOdometry = None


# ---------------- QoS ----------------
def qos_px4():
    q = QoSProfile(depth=10)
    q.reliability = ReliabilityPolicy.BEST_EFFORT
    q.durability = DurabilityPolicy.VOLATILE
    return q


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def yaw_from_quat_wxyz(q):
    """PX4 VehicleOdometry.q is [w,x,y,z]. Return yaw (rad)."""
    w, x, y, z = q
    s = 2.0 * (w * z + x * y)
    c = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(s, c)


def enu_to_ned_pos(x_e, y_e, z_e):
    # ENU: (E, N, U) -> NED: (N, E, D)
    return (y_e, x_e, -z_e)


def enu_to_ned_vel(vx_e, vy_e, vz_e):
    return (vy_e, vx_e, -vz_e)


class MocapOrOdomPID(Node):
    def __init__(self, args):
        super().__init__("mocap_or_odom_pid_pos2vel_offboard")

        self.hz = float(args.hz)
        self.dt = 1.0 / self.hz

        # behavior
        self.use_mocap = bool(args.use_mocap)
        self.mocap_is_enu = bool(args.mocap_is_enu)
        self.pose_timeout = float(args.pose_timeout)

        # goal offsets in NED
        self.dx = float(args.dx)  # +North
        self.dy = float(args.dy)  # +East
        self.dz = float(args.dz)  # +Down  (negative dz means UP)

        # PID gains
        self.kp_xy = float(args.kp_xy)
        self.ki_xy = float(args.ki_xy)
        self.kd_xy = float(args.kd_xy)
        self.kp_z = float(args.kp_z)
        self.ki_z = float(args.ki_z)
        self.kd_z = float(args.kd_z)

        # limits
        self.vmax_xy = float(args.vmax_xy)
        self.vmax_z = float(args.vmax_z)

        # offboard / arm control
        self.do_arm = bool(args.arm)
        self.do_offboard = bool(args.offboard)
        self.prestream_sec = float(args.prestream_sec)

        # goal/hold logic
        self.tol_xy = float(args.tol_xy)
        self.tol_z = float(args.tol_z)
        self.hold_time = float(args.hold_time)
        self.hold_ticks_needed = max(1, int(self.hold_time / self.dt))
        self.at_goal_ticks = 0

        # state (NED)
        self.have_px4_odom = False
        self.px4_pos_ned = (0.0, 0.0, 0.0)
        self.px4_vel_ned = (0.0, 0.0, 0.0)
        self.yaw_ned = 0.0
        self.last_px4_time = 0.0

        # mocap state (either ENU or NED depending on args)
        self.have_mocap = False
        self.mocap_pos = (0.0, 0.0, 0.0)
        self.mocap_vel = None  # if you later compute/receive it
        self.last_mocap_time = 0.0

        # origin + goal (NED)
        self.origin_ned = None
        self.goal_ned = None

        # PID integrators
        self.ex_i = 0.0
        self.ey_i = 0.0
        self.ez_i = 0.0

        # offboard state machine
        self.started = False
        self.start_wall = time.time()

        # pubs/subs
        self.pub_cm = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos_px4())
        self.pub_sp = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos_px4())
        self.pub_cmd = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos_px4())

        self.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", self._px4_odom_cb, qos_px4())

        # mocap subscription (optional)
        if self.use_mocap:
            if PoseStamped is not None:
                self.create_subscription(PoseStamped, args.mocap_topic, self._mocap_pose_cb, 10)
                self.get_logger().info(f"Using MOCAP PoseStamped on: {args.mocap_topic}")
            elif NavOdometry is not None:
                self.create_subscription(NavOdometry, args.mocap_topic, self._mocap_odom_cb, 10)
                self.get_logger().info(f"Using MOCAP nav_msgs/Odometry on: {args.mocap_topic}")
            else:
                self.get_logger().warn("No geometry_msgs/nav_msgs available; cannot subscribe to mocap. Falling back to PX4 odom.")
                self.use_mocap = False

        self.timer = self.create_timer(self.dt, self._loop)

        self.get_logger().info(
            f"hz={self.hz:.1f} dt={self.dt:.3f} | "
            f"goal offsets NED (dx,dy,dz)=({self.dx},{self.dy},{self.dz}) | "
            f"vmax xy={self.vmax_xy:.2f} z={self.vmax_z:.2f} | "
            f"arm={self.do_arm} offboard={self.do_offboard} prestream={self.prestream_sec:.2f}s"
        )

    # --------- time helpers ----------
    def _now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def _now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # --------- PX4 commands ----------
    def _send_cmd(self, command, p1=0.0, p2=0.0):
        m = VehicleCommand()
        m.timestamp = self._now_us()
        m.command = int(command)
        m.param1 = float(p1)
        m.param2 = float(p2)
        m.target_system = 1
        m.target_component = 1
        m.from_external = True
        self.pub_cmd.publish(m)

    def _arm(self):
        self._send_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0, 0.0)

    def _disarm(self):
        self._send_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0, 0.0)

    def _set_offboard(self):
        # PX4 offboard: VEHICLE_CMD_DO_SET_MODE param1=1 (custom), param2=6 (offboard)
        self._send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

    # --------- publishers ----------
    def _pub_mode_vel(self):
        cm = OffboardControlMode()
        cm.timestamp = self._now_us()
        cm.position = False
        cm.velocity = True
        cm.acceleration = False
        cm.attitude = False
        cm.body_rate = False
        self.pub_cm.publish(cm)

    def _pub_vel_sp_ned(self, vx, vy, vz):
        sp = TrajectorySetpoint()
        sp.timestamp = self._now_us()
        sp.position = [math.nan, math.nan, math.nan]
        sp.velocity = [float(vx), float(vy), float(vz)]
        sp.yaw = float(self.yaw_ned)
        self.pub_sp.publish(sp)

    # --------- callbacks ----------
    def _px4_odom_cb(self, m: VehicleOdometry):
        self.px4_pos_ned = (float(m.position[0]), float(m.position[1]), float(m.position[2]))
        self.px4_vel_ned = (float(m.velocity[0]), float(m.velocity[1]), float(m.velocity[2]))
        self.yaw_ned = yaw_from_quat_wxyz(m.q)
        self.have_px4_odom = True
        self.last_px4_time = self._now_s()

    def _mocap_pose_cb(self, m: PoseStamped):
        x = float(m.pose.position.x)
        y = float(m.pose.position.y)
        z = float(m.pose.position.z)
        if self.mocap_is_enu:
            self.mocap_pos = enu_to_ned_pos(x, y, z)
        else:
            self.mocap_pos = (x, y, z)  # already NED
        self.have_mocap = True
        self.last_mocap_time = self._now_s()

    def _mocap_odom_cb(self, m: NavOdometry):
        x = float(m.pose.pose.position.x)
        y = float(m.pose.pose.position.y)
        z = float(m.pose.pose.position.z)
        if self.mocap_is_enu:
            self.mocap_pos = enu_to_ned_pos(x, y, z)
        else:
            self.mocap_pos = (x, y, z)
        # velocity if present
        vx = float(m.twist.twist.linear.x)
        vy = float(m.twist.twist.linear.y)
        vz = float(m.twist.twist.linear.z)
        self.mocap_vel = enu_to_ned_vel(vx, vy, vz) if self.mocap_is_enu else (vx, vy, vz)
        self.have_mocap = True
        self.last_mocap_time = self._now_s()

    # --------- pose source selection ----------
    def _get_pose_source_ned(self):
        now = self._now_s()

        if self.use_mocap and self.have_mocap and (now - self.last_mocap_time) <= self.pose_timeout:
            pos = self.mocap_pos
            vel = self.mocap_vel  # can be None; we'll fall back to px4 vel if needed
            return True, pos, vel

        if self.have_px4_odom and (now - self.last_px4_time) <= self.pose_timeout:
            return True, self.px4_pos_ned, self.px4_vel_ned

        return False, (0.0, 0.0, 0.0), None

    # --------- core control ----------
    def _loop(self):
        ok, pos_ned, vel_ned = self._get_pose_source_ned()

        # Always keep publishing offboard “mode” + a safe setpoint once we start trying
        # (prevents PX4 from timing out if you do offboard).
        self._pub_mode_vel()

        if not ok:
            # no valid pose -> safe
            self._pub_vel_sp_ned(0.0, 0.0, 0.0)
            if not self.started:
                # still waiting for pose to latch origin
                return
            return

        # latch origin + goal
        if self.origin_ned is None:
            self.origin_ned = pos_ned
            self.goal_ned = (self.dx, self.dy, self.dz)  # relative goal in NED (origin becomes 0,0,0)
            # Reset PID
            self.ex_i = self.ey_i = self.ez_i = 0.0
            self.at_goal_ticks = 0
            self.started = True
            self.start_wall = time.time()
            self.get_logger().info(
                f"Origin latched (NED): {self.origin_ned}. "
                f"Goal (relative NED): {self.goal_ned}"
            )

        # relative position (start is 0,0,0)
        x = pos_ned[0] - self.origin_ned[0]
        y = pos_ned[1] - self.origin_ned[1]
        z = pos_ned[2] - self.origin_ned[2]

        gx, gy, gz = self.goal_ned
        ex = gx - x
        ey = gy - y
        ez = gz - z

        # velocity for D term
        if vel_ned is None:
            vx_m, vy_m, vz_m = self.px4_vel_ned  # fallback
        else:
            vx_m, vy_m, vz_m = vel_ned

        # ---- OFFBOARD ENTRY (after prestream) ----
        t_since_start = time.time() - self.start_wall
        if self.do_offboard and t_since_start < self.prestream_sec:
            # prestream zeros until it’s time to switch
            self._pub_vel_sp_ned(0.0, 0.0, 0.0)
            return

        if self.do_offboard and t_since_start >= self.prestream_sec and not hasattr(self, "_did_switch"):
            # one-time arm/offboard
            if self.do_arm:
                self._arm()
            self._set_offboard()
            self._did_switch = True
            self.get_logger().info("Sent ARM (if enabled) + OFFBOARD mode.")

        # PID integrators with clamp
        self.ex_i += ex * self.dt
        self.ey_i += ey * self.dt
        self.ez_i += ez * self.dt

        ix = clamp(self.ki_xy * self.ex_i, -self.vmax_xy, self.vmax_xy) if self.ki_xy != 0.0 else 0.0
        iy = clamp(self.ki_xy * self.ey_i, -self.vmax_xy, self.vmax_xy) if self.ki_xy != 0.0 else 0.0
        iz = clamp(self.ki_z * self.ez_i,  -self.vmax_z,  self.vmax_z)  if self.ki_z  != 0.0 else 0.0

        if self.ki_xy != 0.0:
            self.ex_i = ix / self.ki_xy
            self.ey_i = iy / self.ki_xy
        if self.ki_z != 0.0:
            self.ez_i = iz / self.ki_z

        # PID output (world/NED velocity)
        vx_cmd = (self.kp_xy * ex) + ix + (-self.kd_xy * vx_m)
        vy_cmd = (self.kp_xy * ey) + iy + (-self.kd_xy * vy_m)
        vz_cmd = (self.kp_z  * ez) + iz + (-self.kd_z  * vz_m)

        # saturate
        vx_cmd = clamp(vx_cmd, -self.vmax_xy, self.vmax_xy)
        vy_cmd = clamp(vy_cmd, -self.vmax_xy, self.vmax_xy)
        vz_cmd = clamp(vz_cmd, -self.vmax_z,  self.vmax_z)

        # goal hold detection
        in_band = (abs(ex) < self.tol_xy) and (abs(ey) < self.tol_xy) and (abs(ez) < self.tol_z)
        self.at_goal_ticks = self.at_goal_ticks + 1 if in_band else 0

        if self.at_goal_ticks >= self.hold_ticks_needed:
            # keep offboard alive but command 0 velocity
            self._pub_vel_sp_ned(0.0, 0.0, 0.0)
        else:
            self._pub_vel_sp_ned(vx_cmd, vy_cmd, vz_cmd)


def parse_args():
    p = argparse.ArgumentParser()

    # timing
    p.add_argument("--hz", type=float, default=50.0)

    # pose source
    p.add_argument("--use-mocap", action="store_true", help="Use OptiTrack/NatNet topic if available; else use PX4 odom.")
    p.add_argument("--mocap-topic", type=str, default="/mocap/pose", help="PoseStamped or nav_msgs/Odometry topic from NatNet.")
    p.add_argument("--mocap-is-enu", action="store_true", help="If mocap topic is ENU (common), convert to NED.")
    p.add_argument("--pose-timeout", type=float, default=0.5, help="Seconds before pose is considered stale.")

    # goal in NED (relative)
    p.add_argument("--dx", type=float, default=0.0, help="+North (m) from start")
    p.add_argument("--dy", type=float, default=0.0, help="+East (m) from start")
    p.add_argument("--dz", type=float, default=-1.5, help="+Down (m) from start (negative means UP)")

    # PID
    p.add_argument("--kp-xy", type=float, default=0.8)
    p.add_argument("--ki-xy", type=float, default=0.0)
    p.add_argument("--kd-xy", type=float, default=0.4)
    p.add_argument("--kp-z", type=float, default=1.0)
    p.add_argument("--ki-z", type=float, default=0.0)
    p.add_argument("--kd-z", type=float, default=0.5)

    # limits
    p.add_argument("--vmax-xy", type=float, default=0.3)
    p.add_argument("--vmax-z", type=float, default=0.3)

    # offboard enabling (OFF by default for safety)
    p.add_argument("--arm", action="store_true", help="Send ARM command (use in sim).")
    p.add_argument("--offboard", action="store_true", help="Send OFFBOARD mode command (use in sim).")
    p.add_argument("--prestream-sec", type=float, default=1.0, help="Seconds of prestreaming setpoints before offboard.")

    # goal hold
    p.add_argument("--tol-xy", type=float, default=0.05)
    p.add_argument("--tol-z", type=float, default=0.05)
    p.add_argument("--hold-time", type=float, default=0.5)

    return p.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = MocapOrOdomPID(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # keep it safe on shutdown
        try:
            node._pub_mode_vel()
            node._pub_vel_sp_ned(0.0, 0.0, 0.0)
            # only disarm if you're in sim and you want it
            # node._disarm()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
