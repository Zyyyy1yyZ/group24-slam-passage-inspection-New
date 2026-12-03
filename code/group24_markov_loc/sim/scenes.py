"""Generic scene loading for the offline simulator.

* ``walls_from_sdf(path)``: static box models (walls, dividers) from a Gazebo
  .sdf / .sdf.xacro world -> [(cx, cy, sx, sy), ...] in the world frame.
* ``fit_map_from_world(grid, walls)``: SLAM's ``map`` frame starts at the robot's
  spawn pose, so map = world shifted (and possibly rotated).  We find that shift
  by scan matching: simulated noise-free scans from many poses are scored against
  the SLAM map's likelihood field; the best-scoring region is a plateau (walls are
  drawn about one cell thick) and we return its centre.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from math import cos, sin

import numpy as np

from markov_loc.localiser import MarkovLocaliser
from .scene_a import Lidar, raycast_boxes


def walls_from_sdf(path):
    text = open(path, encoding="utf-8").read()
    # drop xacro-only tags so the plain XML parser can read the file
    text = re.sub(r"<xacro:[^>]*?/>", "", text)
    text = re.sub(r"</?xacro:[^>]*>", "", text)
    root = ET.fromstring(text)
    walls = []
    for model in root.iter("model"):
        pose = model.find("pose")
        box = model.find(".//collision/geometry/box/size")
        if pose is None or box is None:
            continue
        px, py, _pz, _r, _p, yaw = (float(v) for v in pose.text.split())
        sx, sy, _sz = (float(v) for v in box.text.split())
        if abs(yaw) > 1e-6:
            raise ValueError(f"rotated wall '{model.get('name')}' not supported")
        walls.append((model.get("name"), px, py, sx, sy))
    return walls


def boxes_in_map(walls, offset, yaw=0.0):
    """Axis-aligned (xmin, ymin, xmax, ymax) in the map frame (yaw must be ~0)."""
    out = []
    c, s = cos(yaw), sin(yaw)
    for _name, cx, cy, sx, sy in walls:
        mx, my = c * cx - s * cy + offset[0], s * cx + c * cy + offset[1]
        out.append((mx - sx / 2, my - sy / 2, mx + sx / 2, my + sy / 2))
    return np.array(out, float)


def fit_map_from_world(grid, walls, guess=(2.0, 0.0), search=0.12, step=0.005, n_poses=80, seed=0,
                       near_origin=None, near_point=(0.0, 0.0)):
    """Return (dx, dy) with map = world + (dx, dy), and the plateau size.

    near_origin: if set (metres), only poses within this distance of the map origin
    (the robot's start) are used.  SLAM maps drift: the map frame is defined at the
    start, so the transform should be fitted there, not averaged over a distorted
    far side of the map.
    """
    loc = MarkovLocaliser(grid)
    lid = Lidar(sigma=0.0)
    rng = np.random.default_rng(seed)
    # sample poses in free space of the map (shifted back to the world by the guess)
    mask = loc.free_mask.copy()
    if near_origin is not None:
        mask &= np.hypot(loc.xs[None, :] - near_point[0], loc.ys[:, None] - near_point[1]) <= near_origin
    jj, ii = np.nonzero(mask)
    pick = rng.choice(len(jj), size=min(n_poses, len(jj)), replace=False)
    poses = [(loc.xs[ii[k]], loc.ys[jj[k]], rng.uniform(-np.pi, np.pi)) for k in pick]
    world_boxes = boxes_in_map(walls, (0.0, 0.0))
    scans = []
    for (mx, my, th) in poses:
        wx, wy = mx - guess[0], my - guess[1]
        r = raycast_boxes(world_boxes, wx, wy, th + lid.angles, lid.max_range)
        ok = r < lid.max_range
        scans.append((wx, wy, th, r[ok], lid.angles[ok]))

    def score(dx, dy):
        tot = 0.0
        for wx, wy, th, r, a in scans:
            ex = wx + dx + r * np.cos(th + a)
            ey = wy + dy + r * np.sin(th + a)
            row, col = grid.world_to_cell(ex, ey)
            tot += loc.log_field[row + loc.pad, col + loc.pad].sum()
        return tot

    ds = np.arange(-search, search + 1e-9, step)
    S = np.array([[score(guess[0] + dx, guess[1] + dy) for dx in ds] for dy in ds])
    best = S.max()
    plateau = S >= best - 1e-6 * max(1.0, abs(best))
    if plateau.sum() == 0:
        plateau = S == best
    jy, ix = np.nonzero(plateau)
    dx = guess[0] + ds[ix].mean()
    dy = guess[1] + ds[jy].mean()
    return (float(dx), float(dy)), dict(best_score=float(best), plateau_cells=int(plateau.sum()),
                                        plateau_x=(float(guess[0] + ds[ix].min()), float(guess[0] + ds[ix].max())),
                                        plateau_y=(float(guess[1] + ds[jy].min()), float(guess[1] + ds[jy].max())))


def drive_route(goals, start, v=0.2, w=0.8, dt=0.1):
    """Turn-drive-turn through goals [(x, y, yaw_or_None), ...] like a Nav2 goal sequence.

    Returns (poses, goal_index): goal_index[i] = index into poses where goal i was reached.
    """
    from .scene_a import wrap
    from math import atan2, hypot
    poses = [np.array(start, float)]
    x, y, th = start
    reached = []

    def turn_to(target):
        nonlocal th
        while abs(wrap(target - th)) > 1e-3:
            th = wrap(th + np.clip(wrap(target - th), -w * dt, w * dt))
            poses.append(np.array([x, y, th]))

    for gx, gy, gyaw in goals:
        if hypot(gx - x, gy - y) > 1e-6:
            turn_to(atan2(gy - y, gx - x))
            d = hypot(gx - x, gy - y)
            n = max(1, int(np.ceil(d / (v * dt))))
            x0, y0 = x, y
            for s in range(1, n + 1):
                x, y = x0 + (gx - x0) * s / n, y0 + (gy - y0) * s / n
                poses.append(np.array([x, y, th]))
        if gyaw is not None:
            turn_to(gyaw)
        reached.append(len(poses) - 1)
    return np.array(poses), reached


def lidar_pose(base_pose, lidar_x=0.0, lidar_y=0.0):
    x, y, th = base_pose
    return (x + lidar_x * cos(th) - lidar_y * sin(th), y + lidar_x * sin(th) + lidar_y * cos(th), th)
