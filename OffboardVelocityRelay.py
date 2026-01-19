#!/usr/bin/env python3

# Run this in terminal 1 : python3 offboard_vel_relay_body2.py --cmd-timeout 0.3 --offboard-prestream 0.8

"""
OFFBOARD VELOCITY RELAY (BODY COMMANDS IN, PX4 LOCAL OUT)
- NO TAKEOFF, NO ARM
- Start while already hovering in Position mode
- Prestreams zero velocity, then switches to OFFBOARD
- Subscribes to /cmd_vel (geometry_msgs/Twist) interpreted as BODY frame:
      x = forward (m/s), y = right (m/s), z = down (m/s)
- Rotates BODY -> PX4 local (NED) using yaw from VehicleOdometry
- Publishes PX4 TrajectorySetpoint.velocity continuously
- If /cmd_vel is stale, commands zero velocity
"""

import math
import csv
import argparse
import os
import uuid
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleOdometry
from geometry_msgs.msg import Twist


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


class OffboardVelRelayBody(Node):
    def __init__(
        self,
        cmd_topic="/cmd_vel",
        hz=50.0,
        offboard_prestream=0.8,
        cmd_timeout=0.3,
        vmax_xy=0.8,
        vmax_z=0.6,
        require_first_cmd=True,
        log_path="",
    ):
        super().__init__("offboard_vel_relay_body")

        self.dt = 1.0 / float(hz)
        self.t0 = self.get_clock().now()
        self.offboard_prestream = float(max(0.1, offboard_prestream))

        self.cmd_timeout = float(max(0.0, cmd_timeout))
        self.vmax_xy = float(abs(vmax_xy))
        self.vmax_z = float(abs(vmax_z))
        self.require_first_cmd = bool(require_first_cmd)

        self.have_odom = False
        self.yaw = 0.0

        self.cmd_bx = 0.0
        self.cmd_by = 0.0
        self.cmd_bz = 0.0
        self.last_cmd_t = None
        self.seen_first_cmd = False

        self.phase = "init"

        self.pub_cm = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", qos_px4()
        )
        self.pub_sp = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos_px4()
        )
        self.pub_cmd = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", qos_px4()
        )

        self.create_subscription(
            VehicleOdometry, "/fmu/out/vehicle_odometry", self._odom_cb, qos_px4()
        )
        self.create_subscription(
            Twist, cmd_topic, self._cmd_cb, qos_cmd()
        )

        run_id = uuid.uuid4().hex[:8]
        if not log_path:
            ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            os.makedirs("/home/root/logs", exist_ok=True)
            log_path = f"/home/root/logs/offboard_body_relay_{ts}_{run_id}.csv"

        self.log_f = open(log_path, "w", newline="")
        self.log_w = csv.writer(self.log_f)
        self.log_w.writerow(["t_sec","phase","bx","by","bz","vx_sp","vy_sp","vz_sp","x","y","z","vx_m","vy_m","vz_m","stale","yaw"])

        self.timer = self.create_timer(self.dt, self._loop)

        self.get_logger().info("OFFBOARD BODY-VELOCITY RELAY started (NO ARM/NO TAKEOFF)")
        self.get_logger().info(f"Run ID: {run_id} | wall_time_utc={datetime.utcnow().isoformat()}Z")
        self.get_logger().info(f"Listening on {cmd_topic} as BODY cmd: x=fwd, y=right, z=down")
        self.get_logger().info(f"hz={hz:.1f}, prestream={self.offboard_prestream:.2f}s, cmd_timeout={self.cmd_timeout:.2f}s")
        self.get_logger().info(f"limits: vmax_xy={self.vmax_xy:.2f}, vmax_z={self.vmax_z:.2f}")
        if self.require_first_cmd:
            self.get_logger().info("Will NOT switch to OFFBOARD until at least 1 cmd is received (safer).")

    def _now_s(self):
        return (self.get_clock().now() - self.t0).nanoseconds * 1e-9

    def _now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def _odom_cb(self, m: VehicleOdometry):
        w, xq, yq, zq = m.q
        s = 2.0 * (w * zq + xq * yq)
        c = 1.0 - 2.0 * (yq * yq + zq * zq)
        self.yaw = math.atan2(s, c)
        self.have_odom = True

        self.x = m.position[0]
        self.y = m.position[1]
        self.z = m.position[2]
        self.vx_m = m.velocity[0]
        self.vy_m = m.velocity[1]
        self.vz_m = m.velocity[2]

    def _cmd_cb(self, msg: Twist):
        self.cmd_bx = msg.linear.x
        self.cmd_by = msg.linear.y
        self.cmd_bz = msg.linear.z
        self.last_cmd_t = self._now_s()
        self.seen_first_cmd = True

    def _loop(self):
        t = self._now_s()

        cm = OffboardControlMode()
        cm.timestamp = self._now_us()
        cm.velocity = True
        self.pub_cm.publish(cm)

        stale = True
        if self.last_cmd_t is not None:
            stale = (t - self.last_cmd_t) > self.cmd_timeout

        bx, by, bz = (0.0, 0.0, 0.0) if stale else (self.cmd_bx, self.cmd_by, self.cmd_bz)

        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        vx = clamp(cy * bx - sy * by, -self.vmax_xy, self.vmax_xy)
        vy = clamp(sy * bx + cy * by, -self.vmax_xy, self.vmax_xy)
        vz = clamp(bz, -self.vmax_z, self.vmax_z)

        sp = TrajectorySetpoint()
        sp.timestamp = self._now_us()
        sp.velocity = [vx, vy, vz]
        self.pub_sp.publish(sp)

        self.log_w.writerow([
            f"{t:.6f}", self.phase,
            bx, by, bz,
            vx, vy, vz,
            self.x, self.y, self.z,
            self.vx_m, self.vy_m, self.vz_m,
            int(stale), self.yaw
        ])
        self.log_f.flush()

        if self.phase == "init" and self.have_odom and self.seen_first_cmd and t >= self.offboard_prestream:
            cmd = VehicleCommand()
            cmd.timestamp = self._now_us()
            cmd.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
            cmd.param1 = 1
            cmd.param2 = 6
            cmd.target_system = 1
            cmd.target_component = 1
            cmd.from_external = True
            self.pub_cmd.publish(cmd)
            self.phase = "offboard"
            self.get_logger().info("Phase: OFFBOARD (relay active)")


def main():
    rclpy.init()
    node = OffboardVelRelayBody()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
