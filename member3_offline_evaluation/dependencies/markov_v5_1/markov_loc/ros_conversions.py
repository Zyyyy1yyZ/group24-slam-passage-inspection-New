"""Pure helpers between ROS messages and the numpy localiser (no rclpy import,
so they can be unit-tested without ROS)."""
from __future__ import annotations

import json
from math import atan2, cos, sin

import numpy as np

from .grid_map import GridMap


def yaw_from_quaternion(q) -> float:
    return atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quaternion_from_yaw(yaw: float):
    return 0.0, 0.0, sin(yaw / 2.0), cos(yaw / 2.0)       # x, y, z, w


def grid_from_occupancy_msg(msg) -> GridMap:
    info = msg.info
    yaw = yaw_from_quaternion(info.origin.orientation)
    if abs(yaw) > 1e-3:
        raise ValueError("Only maps with zero origin yaw are supported (SLAM Toolbox default).")
    return GridMap.from_occupancy_values(msg.data, info.width, info.height, info.resolution,
                                         (info.origin.position.x, info.origin.position.y))


def scan_arrays(msg):
    """LaserScan -> (ranges, angles); invalid readings become inf."""
    r = np.asarray(msg.ranges, dtype=float)
    a = msg.angle_min + np.arange(r.size) * msg.angle_increment
    bad = ~np.isfinite(r) | (r < msg.range_min) | (r > msg.range_max)
    r = r.copy()
    r[bad] = np.inf
    return r, a


def pose_from_odometry(msg):
    p = msg.pose.pose
    return (p.position.x, p.position.y, yaw_from_quaternion(p.orientation))


def covariance_6x6(cov3):
    """3x3 (x, y, yaw) covariance -> row-major 36-vector for PoseWithCovariance."""
    c = np.asarray(cov3, float)
    out = np.zeros((6, 6))
    out[0:2, 0:2] = c[0:2, 0:2]
    out[0:2, 5] = c[0:2, 2]
    out[5, 0:2] = c[2, 0:2]
    out[5, 5] = c[2, 2]
    out[2, 2] = out[3, 3] = out[4, 4] = 1e-6       # unused dimensions
    return out.reshape(-1).tolist()


def belief_to_occupancy_values(loc):
    """xy marginal scaled to 0..100 (for RViz), -1 where the robot cannot be."""
    marg = loc.belief.sum(axis=0)
    vals = np.round(100 * marg / max(marg.max(), 1e-300)).astype(np.int8)
    vals[~loc.free_mask] = -1
    return vals.reshape(-1).tolist()


def status_json(summary, slam_ok=None, slam_d2=None, stamp_sec=None) -> str:
    d = {
        "status": summary.status,
        "x": round(summary.x, 4), "y": round(summary.y, 4), "theta": round(summary.theta, 4),
        "sigma_xy": round(summary.sigma_xy, 4),
        "sigma_theta_deg": round(float(np.rad2deg(summary.sigma_theta)), 3),
        "cov": [[round(v, 8) for v in row] for row in summary.cov],
        "entropy": round(summary.entropy, 4),
        "n_modes": summary.n_modes,
        "main_mode_mass": round(summary.main_mode_mass, 4),
        "modes": [[round(v, 3) for v in m] for m in summary.mode_centres],
        "scan_fit": round(summary.scan_fit, 4),
        "fit_ratio": round(summary.fit_ratio, 4),
        "recovery": summary.recovery,
        "slam_consistent": slam_ok,
        "slam_mahalanobis_sq": None if slam_d2 is None else round(slam_d2, 3),
        "stamp": stamp_sec,
    }
    return json.dumps(d)
