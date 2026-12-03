"""Lightweight 2-D simulator of Scene A for offline validation.

The *true* world is rebuilt from the wall boxes in ``two_rooms.sdf.xacro``
(Member 1's Gazebo world) and ray-cast analytically, while the localiser uses
the SLAM map ``map.pgm``.  So the filter is tested against a real SLAM map with
its real errors (walls about one cell thicker, quantisation), not against the
same grid that generated the data.

Frames: the SLAM ``map`` frame starts at the robot spawn pose, about world
(-2, 0, 0).  Scan-matching the true walls against map.pgm gives
map = world + (2.025, 0.02) with no rotation (the best-fit region is +-0.015 m,
+-0.25 deg wide because SLAM draws walls one cell thick).  All coordinates
below are in the map frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, cos, hypot, pi, sin

import numpy as np

MAP_FROM_WORLD = np.array([2.025, 0.02])

# (centre_x, centre_y, size_x, size_y) in the Gazebo world frame
SCENE_A_WALLS_WORLD = [
    (-4.0, 0.0, 0.15, 5.0),     # west
    (4.0, 0.0, 0.15, 5.0),      # east
    (0.0, 2.5, 8.15, 0.15),     # north
    (0.0, -2.5, 8.15, 0.15),    # south
    (0.0, 1.55, 0.15, 1.9),     # divider north  -> doorway y in [-0.60, 0.60]
    (0.0, -1.55, 0.15, 1.9),    # divider south
]
DOORWAY_TRUE_WIDTH = 1.20
DOORWAY_CENTRE_MAP = (2.025, 0.02)


def boxes_map_frame(walls_world=SCENE_A_WALLS_WORLD):
    """Axis-aligned boxes as (xmin, ymin, xmax, ymax) in the map frame."""
    out = []
    for cx, cy, sx, sy in walls_world:
        cx, cy = cx + MAP_FROM_WORLD[0], cy + MAP_FROM_WORLD[1]
        out.append((cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2))
    return np.array(out, float)


def raycast_boxes(boxes, x, y, angles, max_range):
    """Exact ray / axis-aligned box intersection (slab method)."""
    dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        tx1 = (boxes[None, :, 0] - x) / dx
        tx2 = (boxes[None, :, 2] - x) / dx
        ty1 = (boxes[None, :, 1] - y) / dy
        ty2 = (boxes[None, :, 3] - y) / dy
    tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    hit = (tmax >= np.maximum(tmin, 0)) & np.isfinite(tmin)
    t = np.where(hit, np.where(tmin > 0, tmin, np.inf), np.inf)
    r = t.min(axis=1)
    return np.minimum(r, max_range)


@dataclass
class Lidar:
    n_beams: int = 360
    max_range: float = 3.5
    min_range: float = 0.12
    sigma: float = 0.01                # range noise [m] (Gazebo TB3 LDS default)
    p_dropout: float = 0.0             # chance a beam returns inf

    @property
    def angles(self):
        return -pi + np.arange(self.n_beams) * (2 * pi / self.n_beams)

    def scan(self, boxes, pose, rng):
        x, y, th = pose
        r = raycast_boxes(boxes, x, y, th + self.angles, self.max_range)
        no_return = r >= self.max_range
        r = r + rng.normal(0, self.sigma, r.shape)
        r[no_return | (r >= self.max_range)] = np.inf
        if self.p_dropout > 0:
            r[rng.random(r.shape) < self.p_dropout] = np.inf
        return r


@dataclass
class OdomNoise:
    trans_rel: float = 0.03            # std of translation error per metre
    rot_rel: float = 0.03              # std of rotation error per radian
    rot_per_m: float = np.deg2rad(1.5) # heading drift per metre driven
    scale: float = 1.0                 # systematic wheel-radius error (1.02 = 2 % over)


def wrap(a):
    return (a + pi) % (2 * pi) - pi


def drive(waypoints, start, v=0.2, w=0.8, dt=0.1):
    """Turn-then-drive through waypoints. Returns an array of true poses."""
    poses = [np.array(start, float)]
    x, y, th = start
    for gx, gy in waypoints:
        target = atan2(gy - y, gx - x)
        while abs(wrap(target - th)) > 1e-3:
            step = np.clip(wrap(target - th), -w * dt, w * dt)
            th = wrap(th + step)
            poses.append(np.array([x, y, th]))
        d = hypot(gx - x, gy - y)
        n = max(1, int(np.ceil(d / (v * dt))))
        for s in range(1, n + 1):
            poses.append(np.array([x + (gx - x) * s / n, y + (gy - y) * s / n, th]))
        x, y = gx, gy
    return np.array(poses)


def make_odometry(true_poses, noise: OdomNoise, rng):
    """Integrate noisy increments of the true motion -> odometry poses."""
    odom = [true_poses[0].copy()]
    for a, b in zip(true_poses[:-1], true_poses[1:]):
        dxw, dyw = b[0] - a[0], b[1] - a[1]
        # motion in the robot frame
        fwd = cos(a[2]) * dxw + sin(a[2]) * dyw
        lat = -sin(a[2]) * dxw + cos(a[2]) * dyw
        dth = wrap(b[2] - a[2])
        dist = hypot(fwd, lat)
        fwd_n = fwd * noise.scale + rng.normal(0, noise.trans_rel * dist + 1e-6)
        dth_n = dth + rng.normal(0, noise.rot_rel * abs(dth) + noise.rot_per_m * dist + 1e-6)
        o = odom[-1]
        mid = o[2] + dth_n / 2
        odom.append(np.array([o[0] + fwd_n * cos(mid) - lat * sin(mid),
                              o[1] + fwd_n * sin(mid) + lat * cos(mid),
                              wrap(o[2] + dth_n)]))
    return np.array(odom)


# A tour of both rooms through the doorway and back to the start (map frame)
SCENE_A_TOUR = [(-1.2, 1.5), (-1.2, -1.5), (1.0, -1.5), (1.2, 0.0), (2.0, 0.0),
                (3.0, 0.0), (4.6, 1.5), (5.2, -1.6), (3.2, -1.2), (2.0, 0.1),
                (0.6, 0.3), (0.0, 0.0)]
