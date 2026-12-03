"""ROS 2 (Jazzy) node: discrete Markov localisation alongside SLAM Toolbox.

Subscribes
    /map   nav_msgs/OccupancyGrid      (SLAM Toolbox, transient-local)
    /odom  nav_msgs/Odometry
    /scan  sensor_msgs/LaserScan
    TF     map -> base_link             (SLAM pose, used only for the consistency check
                                          and, with init_mode=slam, for initialisation)
    TF     base_link -> <scan frame>    (LiDAR mounting)

Publishes
    /markov_loc/pose    geometry_msgs/PoseWithCovarianceStamped  (frame: map)
    /markov_loc/status  std_msgs/String, JSON:
        {"status": "RELIABLE|DEGRADED|AMBIGUOUS|LOST", "sigma_xy", "sigma_theta_deg",
         "cov", "entropy", "n_modes", "modes", "scan_fit", "fit_ratio", "recovery",
         "slam_consistent", "slam_mahalanobis_sq", "stamp", ...}
    /markov_loc/belief  nav_msgs/OccupancyGrid  (xy marginal for RViz, throttled)

Services (std_srvs/Trigger)
    /markov_loc/reinitialise        restart tracking around the current SLAM pose
    /markov_loc/global_localisation restart from a uniform belief

Run:  ros2 run group24_markov_loc markov_localiser --ros-args --params-file config/markov_loc.yaml
"""
from __future__ import annotations

import time
import json
from math import hypot

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data

STATUS_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                        reliability=ReliabilityPolicy.RELIABLE)
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .localiser import LocaliserConfig, MarkovLocaliser, wrap
from .ros_conversions import (belief_to_occupancy_values, covariance_6x6, grid_from_occupancy_msg,
                              pose_from_odometry, quaternion_from_yaw, scan_arrays, status_json,
                              yaw_from_quaternion)
from .consistency import SlamGuard
from .uncertainty import StatusThresholds, mahalanobis_sq, summarise


class MarkovLocaliserNode(Node):
    def __init__(self):
        super().__init__("markov_localiser")
        p = self.declare_parameter
        p("map_frame", "map")
        p("base_frame", "base_link")
        p("init_mode", "slam")                 # slam | pose | uniform
        p("initial_pose", [0.0, 0.0, 0.0])
        p("initial_sigma_xy", 0.10)
        p("initial_sigma_theta_deg", 10.0)
        p("update_min_d", 0.10)
        p("update_min_a_deg", 10.0)
        p("map_update_period", 2.0)
        p("belief_publish_period", 1.0)
        # LocaliserConfig fields (same names)
        defaults = LocaliserConfig()
        for name in ("stride", "n_theta", "min_clearance", "alpha1", "alpha2", "alpha3", "alpha4",
                     "sigma_hit", "z_hit", "z_rand", "n_beams", "max_range", "likelihood_weight",
                     "tracking_window", "injection_ratio", "global_after_bad_updates", "p_unknown_hit"):
            p(name, getattr(defaults, name))
        p("heading_window_deg", float(np.rad2deg(defaults.heading_window)))
        p("slam_reanchor_after", 3)            # consecutive SLAM-inconsistent updates; 0 = off
        # StatusThresholds fields
        tdef = StatusThresholds()
        for name in ("reliable_sigma_xy", "lost_sigma_xy", "lost_main_mass", "mode_min_mass",
                     "mode_separation", "slam_chi2", "degraded_fit_ratio"):
            p("status_" + name, getattr(tdef, name))
        p("status_reliable_sigma_theta_deg", float(np.rad2deg(tdef.reliable_sigma_theta)))

        g = lambda n: self.get_parameter(n).value
        self.cfg = LocaliserConfig(**{n: g(n) for n in (
            "stride", "n_theta", "min_clearance", "alpha1", "alpha2", "alpha3", "alpha4", "sigma_hit",
            "z_hit", "z_rand", "n_beams", "max_range", "likelihood_weight", "tracking_window",
            "injection_ratio", "global_after_bad_updates", "p_unknown_hit")},
            heading_window=float(np.deg2rad(g("heading_window_deg"))) if g("heading_window_deg") > 0 else None)
        self.guard = SlamGuard(after=int(g("slam_reanchor_after")))
        self.thresholds = StatusThresholds(
            **{n: g("status_" + n) for n in ("reliable_sigma_xy", "lost_sigma_xy", "lost_main_mass",
                                             "mode_min_mass", "mode_separation", "slam_chi2",
                                             "degraded_fit_ratio")},
            reliable_sigma_theta=float(np.deg2rad(g("status_reliable_sigma_theta_deg"))))
        self.map_frame, self.base_frame = g("map_frame"), g("base_frame")

        self.loc = None
        self.pending_map = None
        self.last_map_build = 0.0
        self.last_belief_pub = 0.0
        self.odom = None
        self.odom_at_update = None
        self.lidar_set = False
        self.last_wait_log = 0.0
        self.last_info_log = 0.0
        self.n_published = 0
        # /markov_loc/observe_now checkpoint support: written by Member 1 on 26 Nov 2026 during
        # integration, merged unchanged into v5.3.
        self.latest_scan = None
        self.latest_odom_stamp = None
        self.last_processed_scan_key = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, map_qos)
        self.create_subscription(Odometry, "/odom", self.on_odom, 20)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, "/markov_loc/pose", 10)
        # v5.3: latched status (TRANSIENT_LOCAL, depth 1).  A subscriber that also asks for
        # TRANSIENT_LOCAL gets the latest status immediately on connecting, instead of
        # waiting up to 1 s for the next re-publish (26 Nov integration: 6 new subscriptions
        # saw no status in their first wait).  Plain (VOLATILE) subscribers still work.
        self.pub_status = self.create_publisher(String, "/markov_loc/status", STATUS_QOS)
        self.pub_belief = self.create_publisher(OccupancyGrid, "/markov_loc/belief", 1)
        self.create_service(Trigger, "/markov_loc/reinitialise", self.srv_reinit)
        self.create_service(Trigger, "/markov_loc/global_localisation", self.srv_global)
        self.create_service(Trigger, "/markov_loc/observe_now", self.srv_observe_now)
        # The filter only updates when the robot moves, so a stationary robot (e.g. at an
        # observation point) would publish nothing.  Re-publish the last status every second
        # so other modules can always read the current confidence.
        self.last_status_data = None
        self.last_status_time = 0.0
        self.create_timer(1.0, self.republish_status)
        self.get_logger().info("Markov localiser waiting for /map, /odom and /scan")

    # ------------------------------------------------------------- inputs
    def on_map(self, msg):
        self.pending_map = msg

    def on_odom(self, msg):
        if self.odom is None:
            self.get_logger().info("First /odom message received")
        self.odom = pose_from_odometry(msg)
        self.latest_odom_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def slam_pose(self):
        try:
            t = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except TransformException:
            return None
        tr = t.transform
        return (tr.translation.x, tr.translation.y, yaw_from_quaternion(tr.rotation))

    def setup_lidar(self, frame_id):
        try:
            t = self.tf_buffer.lookup_transform(self.base_frame, frame_id, Time())
        except TransformException as e:
            now = time.monotonic()
            if now - self.last_wait_log > 5.0:
                self.last_wait_log = now
                self.get_logger().warn(f"No TF {self.base_frame} -> {frame_id} yet: {e}")
            return False
        tr = t.transform
        self.cfg.lidar_x, self.cfg.lidar_y = tr.translation.x, tr.translation.y
        self.cfg.lidar_yaw = yaw_from_quaternion(tr.rotation)
        return True

    def maybe_rebuild_map(self):
        if self.pending_map is None:
            return
        now = time.monotonic()
        if self.loc is not None and now - self.last_map_build < self.get_parameter("map_update_period").value:
            return
        try:
            grid = grid_from_occupancy_msg(self.pending_map)
        except ValueError as e:
            self.get_logger().error(str(e))
            self.pending_map = None
            return
        self.map_header_frame = self.pending_map.header.frame_id or self.map_frame
        self.pending_map = None
        self.last_map_build = now
        if self.loc is None:
            self.loc = MarkovLocaliser(grid, self.cfg)
            self.initialise()
        else:
            self.loc.set_map(grid)

    def initialise(self):
        mode = self.get_parameter("init_mode").value
        sxy = self.get_parameter("initial_sigma_xy").value
        sth = np.deg2rad(self.get_parameter("initial_sigma_theta_deg").value)
        if mode == "uniform":
            self.loc.reset_uniform()
            self.get_logger().info("Initialised: global (uniform) localisation")
            return
        pose = self.slam_pose() if mode == "slam" else None
        if pose is None:
            pose = tuple(self.get_parameter("initial_pose").value)
        self.loc.reset_gaussian(*pose, sigma_xy=sxy, sigma_theta=sth)
        self.get_logger().info(f"Initialised: tracking around ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f})")

    # --------------------------------------------------------------- update
    def on_scan(self, msg, force=False):
        self.latest_scan = msg
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if key == self.last_processed_scan_key:
            return
        if not self.lidar_set:
            self.lidar_set = self.setup_lidar(msg.header.frame_id)
            if not self.lidar_set:
                return
            self.get_logger().info(
                f"LiDAR frame '{msg.header.frame_id}' at x={self.cfg.lidar_x:.3f} y={self.cfg.lidar_y:.3f} "
                f"yaw={np.rad2deg(self.cfg.lidar_yaw):.0f}deg in {self.base_frame}; "
                f"{len(msg.ranges)} beams, range_max={msg.range_max:.1f} m")
        self.maybe_rebuild_map()
        if self.loc is None or self.odom is None:
            now = time.monotonic()
            if now - self.last_wait_log > 5.0:
                self.last_wait_log = now
                missing = [n for n, v in (("/map", self.loc), ("/odom", self.odom)) if v is None]
                self.get_logger().warn(f"Scan received but still waiting for: {', '.join(missing)}")
            return
        cur = self.odom
        if self.odom_at_update is None:
            self.odom_at_update = cur
            self.loc.correct(*scan_arrays(msg))
            self.publish(msg.header.stamp)
            self.last_processed_scan_key = key
            return
        last = self.odom_at_update
        moved = hypot(cur[0] - last[0], cur[1] - last[1])
        turned = abs(float(wrap(cur[2] - last[2])))
        if not force and moved < self.get_parameter("update_min_d").value and \
                turned < np.deg2rad(self.get_parameter("update_min_a_deg").value):
            return
        t0 = time.perf_counter()
        self.loc.predict(*MarkovLocaliser.odometry_to_motion(last, cur))
        self.loc.correct(*scan_arrays(msg))
        self.odom_at_update = cur
        self.publish(msg.header.stamp, (time.perf_counter() - t0) * 1000)
        self.last_processed_scan_key = key

    def publish(self, stamp, ms=None):
        s = summarise(self.loc, self.thresholds)
        slam = self.slam_pose()
        d2 = mahalanobis_sq(s, slam) if slam is not None else None
        ok = None if d2 is None else bool(d2 <= self.thresholds.slam_chi2)
        s, reanchored = self.guard.update(self.loc, s, slam, ok)
        if reanchored:
            self.get_logger().warn(
                f"Markov belief disagreed with SLAM for {self.guard.after} updates: re-initialised around "
                f"the SLAM pose ({slam[0]:.2f}, {slam[1]:.2f}) [re-anchor #{self.guard.n_reanchor}]")

        out = PoseWithCovarianceStamped()
        out.header.stamp = stamp
        out.header.frame_id = self.map_frame
        out.pose.pose.position.x, out.pose.pose.position.y = s.x, s.y
        qx, qy, qz, qw = quaternion_from_yaw(s.theta)
        o = out.pose.pose.orientation
        o.x, o.y, o.z, o.w = qx, qy, qz, qw
        out.pose.covariance = covariance_6x6(s.cov)
        self.pub_pose.publish(out)

        sec = stamp.sec + stamp.nanosec * 1e-9
        self.last_status_data = status_json(s, ok, d2, sec)
        self.last_status_time = time.monotonic()
        self.pub_status.publish(String(data=self.last_status_data))
        self.n_published += 1
        now = time.monotonic()
        if self.n_published == 1 or now - self.last_info_log > 5.0:
            self.last_info_log = now
            self.get_logger().info(
                f"[{self.n_published}] {s.status}  x={s.x:.2f} y={s.y:.2f} th={np.rad2deg(s.theta):.0f}deg  "
                f"sigma={s.sigma_xy * 100:.1f}cm  scan_fit={s.scan_fit:.2f}  slam_ok={ok}"
                + ("" if ms is None else f"  {ms:.0f}ms"))
        if ms is not None and ms > 200:
            self.get_logger().warn(f"Markov update took {ms:.0f} ms; consider stride=3 or n_theta=36")

        now = time.monotonic()
        if now - self.last_belief_pub >= self.get_parameter("belief_publish_period").value:
            self.last_belief_pub = now
            b = OccupancyGrid()
            b.header.stamp = stamp
            b.header.frame_id = self.map_frame
            b.info.resolution = float(self.loc.cell)
            b.info.width, b.info.height = int(self.loc.nx), int(self.loc.ny)
            b.info.origin.position.x = float(self.loc.xs[0] - self.loc.cell / 2)
            b.info.origin.position.y = float(self.loc.ys[0] - self.loc.cell / 2)
            b.info.origin.orientation.w = 1.0
            b.data = belief_to_occupancy_values(self.loc)
            self.pub_belief.publish(b)

    def republish_status(self):
        if self.last_status_data is not None and time.monotonic() - self.last_status_time >= 0.9:
            self.pub_status.publish(String(data=self.last_status_data))

    # ------------------------------------------------------------- services
    def srv_observe_now(self, request, response):
        """One real scan update at an observation checkpoint.

        Uses the normal prediction/correction path, including residual odometry
        below the movement threshold. Never correct the same scan twice.
        """
        if self.latest_scan is None or self.loc is None or self.odom is None:
            response.success, response.message = False, "map, odometry or scan unavailable"
            return response
        stamp = self.latest_scan.header.stamp
        sec = stamp.sec + stamp.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds * 1e-9
        if not (-0.25 <= now - sec <= 2.0):
            response.success, response.message = False, f"scan/clock mismatch or stale scan: age={now-sec:.3f}s"
            return response
        if self.latest_odom_stamp is None or abs(sec - self.latest_odom_stamp) > 1.0:
            response.success, response.message = False, "no odometry close to scan timestamp"
            return response
        key = (stamp.sec, stamp.nanosec)
        before = self.n_published
        already_processed = key == self.last_processed_scan_key
        if not already_processed:
            self.on_scan(self.latest_scan, force=True)
        response.success = self.last_processed_scan_key == key
        response.message = json.dumps({"scan_stamp": sec,
                                       "update_performed": self.n_published > before,
                                       "already_processed": already_processed,
                                       "update_count": self.n_published})
        if response.success:
            self.get_logger().info("Checkpoint observation: " + response.message)
        return response

    def srv_reinit(self, request, response):
        if self.loc is None:
            response.success, response.message = False, "no map yet"
            return response
        pose = self.slam_pose()
        if pose is None:
            response.success, response.message = False, "no map->base_link transform"
            return response
        self.loc.reset_gaussian(*pose, sigma_xy=self.get_parameter("initial_sigma_xy").value,
                                sigma_theta=np.deg2rad(self.get_parameter("initial_sigma_theta_deg").value))
        response.success, response.message = True, f"re-initialised at {pose}"
        return response

    def srv_global(self, request, response):
        if self.loc is None:
            response.success, response.message = False, "no map yet"
            return response
        self.loc.reset_uniform()
        response.success, response.message = True, "global localisation started"
        return response


def main(args=None):
    rclpy.init(args=args)
    node = MarkovLocaliserNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
