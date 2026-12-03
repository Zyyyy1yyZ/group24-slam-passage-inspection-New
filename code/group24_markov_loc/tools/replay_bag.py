#!/usr/bin/env python3
"""Replay a recorded Gazebo run (rosbag2 / mcap) through the Markov localiser offline.

Mirrors ros_node.MarkovLocaliserNode (map swaps every map_update_period, update when the
robot moved >= update_min_d or turned >= update_min_a_deg, SLAM-consistency check) but
without ROS, so localiser changes can be tested on real Gazebo data.

    python3 tools/replay_bag.py BAG_DIR GT_WORLD_CSV [--out out.csv] [--set key=value ...]

Needs: pip install rosbags
"""
import argparse
import csv
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from markov_loc.grid_map import GridMap                                   # noqa: E402
from markov_loc.localiser import LocaliserConfig, MarkovLocaliser, wrap   # noqa: E402
from markov_loc.consistency import SlamGuard                # noqa: E402
from markov_loc.ros_conversions import scan_arrays           # noqa: E402
from markov_loc.uncertainty import StatusThresholds, mahalanobis_sq, summarise  # noqa: E402


def yaw_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def stamp(h):
    return h.stamp.sec + 1e-9 * h.stamp.nanosec


def grid_from_msg(m):
    info = m.info
    return GridMap.from_occupancy_values(m.data, info.width, info.height, info.resolution,
                                         (info.origin.position.x, info.origin.position.y))


def load_gt(path):
    lines = open(path).read().splitlines()
    T = eval(lines[0].split("=", 1)[1])          # (dx, dy, dyaw) world -> map
    a = np.array([[float(v) for v in l.split(",")] for l in lines[2:] if l.strip()])
    return T, a


def gt_at(T, a, t):
    if t < a[0, 0] or t > a[-1, 0]:
        return None
    x = np.interp(t, a[:, 0], a[:, 1]); y = np.interp(t, a[:, 0], a[:, 2])
    yaw = np.interp(t, a[:, 0], np.unwrap(a[:, 3]))
    c, s = math.cos(T[2]), math.sin(T[2])
    return (c * x - s * y + T[0], s * x + c * y + T[1], float(wrap(yaw + T[2])))


def run(bag, gt_csv, overrides=(), out=None, quiet=False, update_min_d=0.10, update_min_a=10.0,
        map_period=2.0, node_hooks=None, odom_at_stamp=False, guard_after=3):
    from rosbags.highlevel import AnyReader
    cfg = LocaliserConfig()
    for kv in overrides:
        k, v = kv.split("=")
        setattr(cfg, k, type(getattr(cfg, k))(eval(v)))
    th = StatusThresholds()
    T, gt = load_gt(gt_csv)
    tf = {}                                     # (parent, child) -> pose
    odom = None
    odom_hist = []
    pending, last_build, loc, last_odom = None, -1e9, None, None
    lidar_set = False
    rows = []
    hooks = node_hooks or {}
    state = {"bad_streak": 0}
    guard = SlamGuard(after=guard_after) if guard_after is not None else None
    with AnyReader([Path(bag)]) as r:
        conns = [c for c in r.connections if c.topic in ("/tf", "/tf_static", "/odom", "/scan", "/map")]
        for conn, logt, raw in r.messages(connections=conns):
            m = r.deserialize(raw, conn.msgtype)
            tp = conn.topic
            if tp in ("/tf", "/tf_static"):
                for t in m.transforms:
                    p = t.transform.translation
                    tf[(t.header.frame_id, t.child_frame_id)] = (p.x, p.y, yaw_q(t.transform.rotation))
                continue
            if tp == "/odom":
                p = m.pose.pose
                odom = (p.position.x, p.position.y, yaw_q(p.orientation))
                odom_hist.append((stamp(m.header), odom))
                continue
            if tp == "/map":
                pending = m
                continue
            # ---- scan
            if not lidar_set:
                bl = tf.get(("base_footprint", "base_link"), (0, 0, 0))
                ls = tf.get(("base_link", m.header.frame_id))
                if ls is None:
                    continue
                cfg.lidar_x, cfg.lidar_y, cfg.lidar_yaw = ls
                lidar_set = True
            wall = logt * 1e-9
            if pending is not None and (loc is None or wall - last_build >= map_period):
                g = grid_from_msg(pending)
                pending, last_build = None, wall
                if loc is None:
                    loc = MarkovLocaliser(g, cfg)
                    sp = slam_pose(tf)
                    loc.reset_gaussian(*(sp or (0, 0, 0)), sigma_xy=0.10, sigma_theta=np.deg2rad(10))
                else:
                    loc.set_map(g)
            if loc is None or odom is None:
                continue
            ranges, angles = scan_arrays(m)
            odom_latest = odom
            if odom_at_stamp:
                odom = odom_interp(odom_hist, stamp(m.header)) or odom
            if last_odom is None:
                last_odom = odom
                loc.correct(ranges, angles)
            else:
                moved = math.hypot(odom[0] - last_odom[0], odom[1] - last_odom[1])
                turned = abs(float(wrap(odom[2] - last_odom[2])))
                if moved < update_min_d and turned < math.radians(update_min_a):
                    odom = odom_latest
                    continue
                loc.predict(*MarkovLocaliser.odometry_to_motion(last_odom, odom))
                loc.correct(ranges, angles)
                last_odom = odom
            odom = odom_latest
            s = summarise(loc, th)
            sp = slam_pose(tf)
            d2 = mahalanobis_sq(s, sp) if sp is not None else None
            ok = None if d2 is None else bool(d2 <= th.slam_chi2)
            if guard is not None:
                s, _ = guard.update(loc, s, sp, ok)
            if "after_update" in hooks:
                s2 = hooks["after_update"](loc, s, sp, ok, state, th)
                if s2 is not None:
                    s = s2
            t = stamp(m.header)
            g = gt_at(T, gt, t)
            if g is None:
                continue
            rows.append(dict(t=t, gt_x=g[0], gt_y=g[1], gt_yaw=g[2], mk_x=s.x, mk_y=s.y, mk_yaw=s.theta,
                             sigma_xy=s.sigma_xy, status=s.status, slam_ok=ok, d2=d2,
                             err=math.hypot(s.x - g[0], s.y - g[1]),
                             yaw_err=math.degrees(wrap(s.theta - g[2])),
                             slam_err=math.hypot(sp[0] - g[0], sp[1] - g[1]) if sp else float("nan"),
                             recovery=getattr(s, "recovery", "")))
            if not quiet and len(rows) % 40 == 0:
                rr = rows[-1]
                print(f"{t - rows[0]['t']:6.1f}s err {100 * rr['err']:6.1f} cm  {rr['status']:9s} slam_ok={ok}",
                      flush=True)
    if guard is not None and not quiet:
        print(f"SLAM re-anchors: {guard.n_reanchor}")
    if out:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def odom_interp(hist, t):
    """Odometry pose at time t (linear interpolation in the recent history)."""
    if len(hist) < 2 or t > hist[-1][0] + 0.05:
        return None
    for k in range(len(hist) - 1, 0, -1):
        if hist[k - 1][0] <= t:
            (t0, a), (t1, b) = hist[k - 1], hist[k]
            f = 0.0 if t1 <= t0 else min(max((t - t0) / (t1 - t0), 0.0), 1.0)
            return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), float(wrap(a[2] + f * wrap(b[2] - a[2]))))
    return None


def slam_pose(tf):
    mo = tf.get(("map", "odom")); ob = tf.get(("odom", "base_footprint")); bl = tf.get(("base_footprint", "base_link"))
    if mo is None or ob is None:
        return None
    p = compose(mo, ob)
    return compose(p, bl) if bl else p


def report(rows, label=""):
    e = np.array([r["err"] for r in rows])
    bad = e > 0.15
    st = [r["status"] for r in rows]
    false_rel = sum(b and s == "RELIABLE" for b, s in zip(bad, st))
    caught = sum(b and (r["slam_ok"] is False or r["status"] != "RELIABLE") for b, r in zip(bad, rows))
    good = e[~bad]
    print(f"{label:28s} n={len(e):3d}  RMSE {100 * np.sqrt((e ** 2).mean()):7.1f} cm  "
          f"good-part RMSE {100 * np.sqrt((good ** 2).mean()) if good.size else float('nan'):5.1f} cm  "
          f"max {100 * e.max():6.1f} cm  >15cm: {bad.sum():3d}  false RELIABLE: {false_rel:3d}  "
          f"flagged: {caught}/{bad.sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bag"); ap.add_argument("gt")
    ap.add_argument("--out"); ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    rows = run(a.bag, a.gt, a.set, a.out)
    report(rows, "replay")
