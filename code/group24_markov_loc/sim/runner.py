"""Run the localiser over a simulated drive, AMCL-style update triggering."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from math import hypot

import numpy as np

from markov_loc.localiser import MarkovLocaliser, wrap
from markov_loc.uncertainty import summarise

from .scene_a import Lidar, boxes_map_frame, make_odometry, OdomNoise


@dataclass
class RunLog:
    t: list = field(default_factory=list)          # index into the true pose array
    true: list = field(default_factory=list)
    est: list = field(default_factory=list)
    odom_only: list = field(default_factory=list)
    summaries: list = field(default_factory=list)
    pos_err: list = field(default_factory=list)
    th_err: list = field(default_factory=list)
    update_ms: list = field(default_factory=list)

    def arrays(self):
        return {k: np.asarray(v) for k, v in self.__dict__.items() if k != "summaries"}


def run(loc: MarkovLocaliser, true_poses, odom_poses, scan_fn,
        min_d=0.10, min_a=np.deg2rad(10), kidnap=None):
    """Feed odometry + scans to the filter.

    scan_fn(i) -> (ranges, angles) for true pose index i.
    kidnap: optional (index, dx, dy, dtheta) applied to the *true* pose from that
            index on, without the odometry knowing about it.
    """
    log = RunLog()
    true_poses = np.array(true_poses, float)
    if kidnap is not None:
        k_i, kdx, kdy, kdth = kidnap
        true_poses[k_i:, 0] += kdx
        true_poses[k_i:, 1] += kdy
        true_poses[k_i:, 2] = wrap(true_poses[k_i:, 2] + kdth)
    last = odom_poses[0]
    odom_start, true_start = odom_poses[0], true_poses[0]

    def record(i, ms):
        s = summarise(loc)
        tp = true_poses[i]
        log.t.append(i)
        log.true.append(tp)
        log.est.append([s.x, s.y, s.theta])
        log.summaries.append(s)
        log.pos_err.append(hypot(s.x - tp[0], s.y - tp[1]))
        log.th_err.append(abs(float(wrap(s.theta - tp[2]))))
        log.update_ms.append(ms)
        log.odom_only.append(odom_poses[i])

    # one correction at the start pose (robot is stationary)
    t0 = time.perf_counter()
    loc.correct(*scan_fn(0, true_poses))
    record(0, 1000 * (time.perf_counter() - t0))
    for i in range(1, len(odom_poses)):
        cur = odom_poses[i]
        if hypot(cur[0] - last[0], cur[1] - last[1]) < min_d and abs(wrap(cur[2] - last[2])) < min_a:
            continue
        t0 = time.perf_counter()
        loc.predict(*MarkovLocaliser.odometry_to_motion(last, cur))
        loc.correct(*scan_fn(i, true_poses))
        record(i, 1000 * (time.perf_counter() - t0))
        last = cur
    return log


def make_scan_fn(lidar: Lidar, boxes, rng, extra_boxes=None, extra_from=0):
    """Scans from the true world; extra_boxes (unmapped obstacles) appear from index extra_from."""
    all_boxes = boxes if extra_boxes is None else np.vstack([boxes, extra_boxes])

    def fn(i, true_poses):
        b = all_boxes if (extra_boxes is not None and i >= extra_from) else boxes
        return lidar.scan(b, true_poses[i], rng), lidar.angles
    return fn
