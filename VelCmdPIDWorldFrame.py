#!/usr/bin/env python3
"""
OptiTrack (PoseStamped) -> ENU->NED -> PID position control -> PX4 Offboard velocity setpoints

Subscribes:
  /drone/pose   geometry_msgs/PoseStamped   (typically OptiTrack via NatNet bridge)

Publishes:
  /fmu/in/offboard_control_mode   px4_msgs/OffboardControlMode
  /fmu/in/trajectory_setpoint     px4_msgs/TrajectorySetpoint   (velocity in PX4 local NED)
  /fmu/in/vehicle_command         px4_msgs/VehicleCommand       (switch to OFFBOARD)

SAFETY:
  - If pose is stale -> command zero velocity
  - Velocity clamps
  - Optional hold_z (ignore z control)
"""

## you run this by: python3 optitrack_pid_to_px4_vel.py --x 0.0 --y 0.0 --z 1.2 --vmax-xy 0.2 --vmax-z 0.1


import math
import argparse
from dataclasses import dataclass

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from geometry_msgs.msg import PoseStamped
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand


def qos_px4():
    q = QoSProfile(depth=10)
    q.reliability = ReliabilityPolicy.BEST_EFFORT
    q.durability = DurabilityPolicy.VOLATILE
    return q


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


@dataclass
class PID:
    kp: float
    ki: float
    kd: float
    i_limit: float

    integ: float = 0.0
    prev_e: float = 0.0

    def reset(self):
        self.integ = 0.0
        self.prev_e = 0.0

    def step(self, e: float, dt: float) -> float:
        # Integrator with clamp (anti-windup)
        self.integ += e * dt
        self.integ = clamp(self.integ, -self.i_limit, self.i_limit)

        # Derivative on error
        de = (e - self.prev_e) / dt if dt > 1e-6 else 0.0
        self.prev_e = e

        return self.kp * e + self.ki * self.integ + self.kd * de


class OptiTrackPIDToPX4Vel(Node):
    def __init__(self, args):
        super().__init__("optitrack_pid_to_px4_vel")

        # === user params ===
        self.hz = float(args.hz)
        self.dt = 1.0 / self.hz

        self.pose_topic = args.pose_topic
        self.pose_timeout = float(args.pose_timeout)

        # Desired position in "controller world" frame (after conversion to NED)
        self.xd = float(args.x)
        self.yd = float(args.y)
        self.zd = float(args.z)

        self.hold_z = bool(args.hold_z)

        # ENU->NED mapping toggle
        self.enu_to_ned = bool(args.enu_to_ned)

        # Velocity clamps
        self.vmax_xy = abs(float(args.vmax_xy))
        self.vmax_z = abs(float(args.vmax_z))

        # OFFBOARD switch after prestream
        self.offboard_prestream = float(max(0.1, args.offboard_prestream))

        # PID gains
        self.pid_x = PID(args.kp_xy, args.ki_xy, args.kd_xy, args.i_limit_xy)
        self.pid_y = PID(args.kp_xy, args.ki_xy, args.kd_xy, args.i_limit_xy)
        self.pid_z = PID(args.kp_z,  args.ki_z,  args.kd_z,  args.i_limit_z)

        # === state ===
        self.t0 = self.get_clock().now()
        self.last_pose_t = None  # seconds since t0

        self.have_pose = False

        # Measured position (in controller frame: NED if enu_to_ned True)
        self.xm = 0.0
        self.ym = 0.0
        self.zm = 0.0

        self.phase = "init"

        # === pubs/subs ===
        self.pub_cm = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos_px4())
        self.pub_sp = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos_px4())
        self.pub_cmd = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos_px4())

        self.create_subscription(PoseStamped, self.pose_topic, self.pose_cb, 10)

        self.timer = self.create_timer(self.dt, self.loop)

        self.get_logger().info(f"Subscribing pose: {self.pose_topic} (PoseStamped)")
        self.get_logger().info(f"Control rate: {self.hz:.1f} Hz | pose_timeout={self.pose_timeout:.2f}s")
        self.get_logger().info(f"ENU->NED: {self.enu_to_ned} | hold_z: {self.hold_z}")
        self.get_logger().info(f"Desired (controller frame): x={self.xd:.2f}, y={self.yd:.2f}, z={self.zd:.2f}")
        self.get_logger().info(f"Clamps: vmax_xy={self.vmax_xy:.2f}, vmax_z={self.vmax_z:.2f}")
        self.get_logger().info("NOTE: Start hovering in Position mode, then run this. NO ARM/NO TAKEOFF here.")

    def now_s(self):
        return (self.get_clock().now() - self.t0).nanoseconds * 1e-9

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def pose_cb(self, msg: PoseStamped):
        # Incoming pose assumed in ENU unless you disable enu_to_ned
        px = msg.pose.position.x
        py = msg.pose.position.y
        pz = msg.pose.position.z

        if self.enu_to_ned:
            # Common mapping: ENU -> NED
            # N = ENU.y, E = ENU.x, D = -ENU.z
            self.xm = py
            self.ym = px
            self.zm = -pz
        else:
            # Use as-is (if your bridge already publishes NED-like)
            self.xm = px
            self.ym = py
            self.zm = pz

        self.have_pose = True
        self.last_pose_t = self.now_s()

    def publish_offboard_keepalive(self):
        cm = OffboardControlMode()
        cm.timestamp = self.now_us()
        cm.velocity = True
        self.pub_cm.publish(cm)

    def publish_velocity_setpoint(self, vx, vy, vz):
        sp = TrajectorySetpoint()
        sp.timestamp = self.now_us()
        sp.velocity = [vx, vy, vz]
        self.pub_sp.publish(sp)

    defdef switch_to_offboard(self):
        cmd = VehicleCommand()
        cmd.timestamp = self.now_us()
        cmd.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
        cmd.param1 = 1.0
        cmd.param2 = 6.0  # OFFBOARD
        cmd.target_system = 1
        cmd.target_component = 1
        cmd.from_external = True
        self.pub_cmd.publish(cmd)

    def loop(self):
        t = self.now_s()

        # Always keep offboard alive
        self.publish_offboard_keepalive()

        # Decide if pose is stale
        stale = True
        if self.have_pose and (self.last_pose_t is not None):
            stale = (t - self.last_pose_t) > self.pose_timeout

        # If we don't have pose, or pose is stale: command zero vel and reset integrators
        if (not self.have_pose) or stale:
            self.pid_x.reset()
            self.pid_y.reset()
            self.pid_z.reset()
            self.publish_velocity_setpoint(0.0, 0.0, 0.0)
            return

        # Position error in controller frame (typically NED)
        ex = self.xd - self.xm
        ey = self.yd - self.ym
        ez = self.zd - self.zm

        # PID -> velocity commands in NED
        vx = self.pid_x.step(ex, self.dt)
        vy = self.pid_y.step(ey, self.dt)
        vz = 0.0 if self.hold_z else self.pid_z.step(ez, self.dt)

        # Clamp
        vx = clamp(vx, -self.vmax_xy, self.vmax_xy)
        vy = clamp(vy, -self.vmax_xy, self.vmax_xy)
        vz = clamp(vz, -self.vmax_z,  self.vmax_z)

        # Publish setpoint
        self.publish_velocity_setpoint(vx, vy, vz)

        # Switch to offboard after prestream time
        if self.phase == "init" and t >= self.offboard_prestream:
            self.switch_to_offboard()
            self.phase = "offboard"
            self.get_logger().info("Phase: OFFBOARD (PID velocity control active)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pose-topic", default="/drone/pose")
    p.add_argument("--hz", type=float, default=50.0)
    p.add_argument("--pose-timeout", type=float, default=0.2)
    p.add_argument("--offboard-prestream", type=float, default=0.8)

    # Desired position (controller frame)
    p.add_argument("--x", type=float, required=True)
    p.add_argument("--y", type=float, required=True)
    p.add_argument("--z", type=float, required=True)

    # Frame mapping
    p.add_argument("--enu-to-ned", action="store_true", default=True)
    p.add_argument("--no-enu-to-ned", dest="enu_to_ned", action="store_false")

    # Safety/limits
    p.add_argument("--vmax-xy", type=float, default=0.3)
    p.add_argument("--vmax-z", type=float, default=0.2)
    p.add_argument("--hold-z", action="store_true", default=False)

    # PID gains (start conservative)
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
    node = OptiTrackPIDToPX4Vel(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
