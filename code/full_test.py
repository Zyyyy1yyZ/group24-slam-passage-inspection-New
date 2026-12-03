#!/usr/bin/env python3
"""Group 24 full-system test in Gazebo: explore -> detect passages -> inspect each -> return.

    python3 ~/group24_full/full_test.py A            (or B, C)
    options: --strategy selective|single   --skip-explore   --max-goals N   --run-name NAME

Needs (see 步骤.txt): run_scene.sh <scene> (Gazebo + SLAM + Nav2) and start_loc.sh (Markov
localiser v5.3) already running, robot still at the spawn point.

selective (proposal method): map width -> LiDAR view -> if UNCERTAIN, a new view on the same side
           (>= 0.30 m away), fuse, decide; at most 3 views (Member 3's limit).
single    (baseline):        one LiDAR view, width >= 0.51 m -> SAFE, no uncertainty, no rescan.

Ground truth (worlds/*_ground_truth.csv) is read only at the very end to score the results.
Output: ~/group24_full/results/<scene>_<strategy>_<time>/  (summary.txt / .csv / .json, map, raw scans)
"""
import argparse
import json
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                                       # noqa: E402
import rclpy                                                              # noqa: E402
from rclpy.action import ActionClient                                     # noqa: E402
from rclpy.executors import MultiThreadedExecutor                         # noqa: E402
from rclpy.node import Node                                               # noqa: E402
from rclpy.parameter import Parameter                                     # noqa: E402
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,  # noqa: E402
                       qos_profile_sensor_data)
from rclpy.time import Time                                               # noqa: E402
from rclpy.duration import Duration                                       # noqa: E402
from geometry_msgs.msg import PoseStamped                                 # noqa: E402
from nav2_msgs.action import NavigateToPose, Spin                         # noqa: E402
from nav_msgs.msg import OccupancyGrid                                    # noqa: E402
from sensor_msgs.msg import LaserScan                                     # noqa: E402
from std_msgs.msg import String                                           # noqa: E402
from std_srvs.srv import Trigger                                          # noqa: E402
from tf2_ros import Buffer, TransformListener                             # noqa: E402

import inspect_core as K                                                  # noqa: E402
from markov_loc.confidence import interpret                               # noqa: E402

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Tester(Node):
    def __init__(self):
        super().__init__("group24_full_test", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.map = None
        self.scans = []
        self.status = None
        self.status_rx = 0.0
        self.lock = threading.Lock()
        self.create_subscription(OccupancyGrid, "/map", self.on_map, LATCHED)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(String, "/markov_loc/status", self.on_status, LATCHED)
        self.tf = Buffer(cache_time=Duration(seconds=30))
        self.tfl = TransformListener(self.tf, self)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.spin_ac = ActionClient(self, Spin, "spin")
        self.observe = self.create_client(Trigger, "/markov_loc/observe_now")

    # ---------------------------------------------------------- callbacks
    def on_map(self, m):
        self.map = m

    def on_scan(self, m):
        with self.lock:
            self.scans.append(m)
            self.scans = self.scans[-40:]

    def on_status(self, m):
        try:
            self.status = json.loads(m.data)
            self.status_rx = time.monotonic()
        except ValueError:
            pass

    # ---------------------------------------------------------- helpers
    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def wait(self, fut, timeout):
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > timeout:
                return None
            time.sleep(0.05)
        return fut.result()

    def robot_pose(self):
        try:
            t = self.tf.lookup_transform("map", "base_link", Time(), timeout=Duration(seconds=0.5)).transform
            return (t.translation.x, t.translation.y, yaw_of(t.rotation))
        except Exception:
            return None

    def navigate(self, x, y, yaw, timeout=150.0):
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        goal.pose = ps
        h = self.wait(self.nav.send_goal_async(goal), 15.0)
        if h is None or not h.accepted:
            return False
        res = self.wait(h.get_result_async(), timeout)
        if res is None:
            self.wait(h.cancel_goal_async(), 5.0)
            return False
        return res.status == 4          # SUCCEEDED

    def spin_once(self):
        if not self.spin_ac.wait_for_server(timeout_sec=2.0):
            return False
        g = Spin.Goal()
        g.target_yaw = 2 * math.pi
        h = self.wait(self.spin_ac.send_goal_async(g), 10.0)
        if h is None or not h.accepted:
            return False
        r = self.wait(h.get_result_async(), 60.0)
        return r is not None and r.status == 4

    def loc_check(self):
        """Fresh localisation at a checkpoint (Member 1's procedure): observe_now -> status newer
        than that scan -> interpret.  NO_DATA: one longer read.  RELOCALISE: spin once, re-check."""
        info = {}
        for attempt in range(2):
            scan_stamp = None
            if self.observe.service_is_ready() or self.observe.wait_for_service(timeout_sec=2.0):
                r = self.wait(self.observe.call_async(Trigger.Request()), 5.0)
                if r is not None and r.success:
                    try:
                        scan_stamp = json.loads(r.message).get("scan_stamp")
                    except ValueError:
                        pass
                info["observe_now"] = None if r is None else {"success": r.success, "message": r.message}
            t0 = time.monotonic()
            limit = 5.0 if attempt == 0 else 15.0
            st = None
            while time.monotonic() - t0 < limit:
                st = self.status
                if st is not None and (scan_stamp is None or float(st.get("stamp", -1)) >= scan_stamp - 1e-3):
                    break
                time.sleep(0.1)
            v = interpret(st)
            info["verdict"], info["status"] = v, st
            if v["level"] in ("OK", "CAUTION"):
                return v["level"], st, info
            if v["level"] == "RELOCALISE" and attempt == 0:
                log("   localisation " + v["reason"] + " -> spin in place and re-check")
                self.spin_once()
                time.sleep(1.0)
                continue
            if v["level"] == "NO_DATA" and attempt == 0:
                log("   no localisation status yet -> waiting up to 15 s")
                continue
        return v["level"], st, info

    def grab_scans(self, k=3, after=None, timeout=10.0):
        """k new scans (stamps after `after`) with the map->laser transform at each scan's time."""
        out, seen = [], set()
        t0 = time.monotonic()
        after = self.now_s() if after is None else after
        while len(out) < k and time.monotonic() - t0 < timeout:
            with self.lock:
                cand = list(self.scans)
            for m in cand:
                st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                if st <= after or st in seen:
                    continue
                try:
                    tr = self.tf.lookup_transform("map", m.header.frame_id, Time.from_msg(m.header.stamp),
                                                  timeout=Duration(seconds=0.3)).transform
                except Exception:
                    continue
                seen.add(st)
                out.append((m, (tr.translation.x, tr.translation.y, yaw_of(tr.rotation)), st))
                if len(out) >= k:
                    break
            time.sleep(0.05)
        return out


# ------------------------------------------------------------------ main flow
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", choices=list("ABCabc"))
    ap.add_argument("--strategy", choices=["selective", "single"], default="selective")
    ap.add_argument("--skip-explore", action="store_true", help="map already built: go straight to inspection")
    ap.add_argument("--max-goals", type=int, default=0)
    ap.add_argument("--goal-timeout", type=float, default=150.0)
    ap.add_argument("--run-name", default="")
    a = ap.parse_args()
    scene = a.scene.upper()
    name = a.run_name or f"{scene}_{a.strategy}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = os.path.join(HERE, "results", name)
    os.makedirs(out, exist_ok=True)
    meta = {"scene": scene, "strategy": a.strategy, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "threshold_m": K.THRESHOLD}

    rclpy.init()
    node = Tester()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()

    log(f"Scene {scene}, strategy {a.strategy} -> {out}")
    log("Waiting for /map, /scan, Markov status and Nav2 ...")
    t0 = time.monotonic()
    while node.map is None or not node.scans or node.status is None:
        if time.monotonic() - t0 > 60:
            missing = [n for n, ok in (("/map", node.map), ("/scan", node.scans), ("/markov_loc/status", node.status))
                       if not ok]
            log("still missing: " + ", ".join(missing) + "  (is run_scene.sh / start_loc.sh running?)")
            t0 = time.monotonic()
        time.sleep(0.5)
    while not node.nav.wait_for_server(timeout_sec=2.0):
        log("  waiting for Nav2 navigate_to_pose ...")
    if not node.observe.wait_for_service(timeout_sec=3.0):
        log("WARNING: /markov_loc/observe_now not found - is the localiser v5.3?  (continuing without it)")
    meta["observe_now_available"] = node.observe.service_is_ready()
    t_start = time.monotonic()

    # 1. exploration (Member 1's goals)
    explore = []
    if not a.skip_explore:
        goals = [tuple(map(float, l.split())) for l in open(os.path.join(HERE, "waypoints", f"scene_{scene.lower()}.txt"))
                 if l.strip()]
        if a.max_goals:
            goals = goals[: a.max_goals] + [(0.0, 0.0)]
        log(f"1/4 Exploring: {len(goals)} goals")
        prev = node.robot_pose() or (0.0, 0.0, 0.0)
        for i, (gx, gy) in enumerate(goals, 1):
            yaw = math.atan2(gy - prev[1], gx - prev[0])
            t1 = time.monotonic()
            ok = node.navigate(gx, gy, yaw, a.goal_timeout)
            st = node.status or {}
            explore.append({"goal": i, "x": gx, "y": gy, "ok": ok, "s": round(time.monotonic() - t1, 1),
                            "loc": st.get("status"), "slam_consistent": st.get("slam_consistent")})
            log(f"   goal {i}/{len(goals)} ({gx:.2f}, {gy:.2f}) {'OK' if ok else 'FAILED'}   loc={st.get('status')}")
            prev = (gx, gy, yaw)
        time.sleep(2.0)

    # 2. map snapshot + Member 3's detection
    m = node.map
    grid = K.write_map_folder(os.path.join(out, "map"), m.info.width, m.info.height, m.info.resolution,
                              m.info.origin.position.x, m.info.origin.position.y, m.data)
    passages = K.detect_passages(os.path.join(out, "map"), grid)
    clr = K.clearance_map(grid)
    log(f"2/4 Map saved; Member 3's detector found {len(passages)} passage candidate(s):")
    for p in passages:
        log(f"   {p['doorway_id']} {p['passage_type']:20s} centre ({p['centre'][0]:.2f}, {p['centre'][1]:.2f}) "
            f"map width {p['measured_width_m']:.3f} -> {p['decision']}  (support {p['count']})")

    # 3. inspect every candidate (nearest first)
    log(f"3/4 Inspecting ({a.strategy})")
    results = []
    todo = list(passages)
    while todo:
        rp = node.robot_pose() or (0.0, 0.0, 0.0)
        todo.sort(key=lambda q: math.hypot(q["centre"][0] - rp[0], q["centre"][1] - rp[1]))
        p = todo.pop(0)
        results.append(inspect(node, p, grid, clr, a.strategy, out, m.info.resolution))

    # 4. return home
    log("4/4 Returning to the start")
    home_ok = node.navigate(0.0, 0.0, 0.0, a.goal_timeout)
    meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), wall_time_s=round(time.monotonic() - t_start, 1),
                returned_home=home_ok, exploration=explore)
    summarise(scene, out, passages, results, meta)
    node.destroy_node()
    rclpy.shutdown()


def inspect(node, p, grid, clr, strategy, out, res):
    pid = p["doorway_id"]
    log(f" {pid}: map width {p['measured_width_m']:.3f} m ({p['passage_type']})")
    max_views = 1 if strategy == "single" else 3
    views, ests, obs = [], [], []
    decision, reason, fused = "UNCERTAIN", "not observed", None
    t0 = time.monotonic()
    for attempt in range(max_views):
        rp = node.robot_pose() or (0.0, 0.0, 0.0)
        cands = (K.viewpoint_candidates(p, grid, clr, rp[:2]) if not views
                 else K.reinspection_viewpoints(p, grid, clr, views))
        reached = None
        for v in cands[:4]:
            log(f"   view {attempt + 1}: going to ({v['x']:.2f}, {v['y']:.2f}) standoff {v['standoff']} lateral {v['lateral']}")
            if node.navigate(v["x"], v["y"], v["yaw"], 120.0):
                reached = v
                break
            log("   navigation failed, next candidate")
        if reached is None:
            reason = "no reachable viewpoint" if not views else reason
            break
        time.sleep(1.0)                                       # let the robot settle
        actual = node.robot_pose()
        level, st, info = node.loc_check()
        o = {"view": reached, "actual_pose": actual, "loc_level": level, "loc_status": st, "loc_check": info}
        if level not in ("OK", "CAUTION"):
            o["result"] = "localisation not reliable: measurement not used"
            obs.append(o)
            decision, reason = "UNVERIFIED_LOCALISATION", info.get("verdict", {}).get("reason", "")
            log(f"   localisation {level}: not measuring here")
            views.append({**reached, "x": actual[0] if actual else reached["x"],
                          "y": actual[1] if actual else reached["y"]})
            continue
        sigma = float(st.get("sigma_xy", 0.05))
        samples = []
        for msg, T, stamp in node.grab_scans(3, after=float(st.get("stamp", 0)) - 1e-3):
            raw = {"stamp": stamp, "frame_id": msg.header.frame_id, "angle_min": msg.angle_min,
                   "angle_increment": msg.angle_increment, "range_min": msg.range_min,
                   "range_max": msg.range_max, "ranges": [float(r) for r in msg.ranges], "T_map_laser": T}
            try:
                s = K.measure_one_scan(msg.ranges, msg.angle_min, msg.angle_increment, T, p, sigma,
                                       max(msg.range_min, 0.12), min(msg.range_max, 3.5))
            except ValueError as e:
                s = {"estimate": None, "error": str(e)}
            s["raw"] = raw
            samples.append(s)
        est = K.median_of_scans(samples)
        o.update(samples=samples, estimate=est)
        views.append({**reached, "x": actual[0] if actual else reached["x"], "y": actual[1] if actual else reached["y"]})
        if est is None:
            log("   no width from this view: " + "; ".join(s.get("error", "") for s in samples))
            obs.append(o)
            if sum(1 for q in obs if q.get("estimate") is None and "samples" in q) >= 2:
                reason = "jambs not measurable from two views"
                break
            continue
        ests.append(est)
        o["naive_decision"] = K.naive_decision(est.width)
        log(f"   LiDAR width {est.width:.3f} m  sigma {est.sigma:.4f}  allowance {est.overestimate_max:.3f}  "
            f"end faces {est.end_face_seen}  flags {est.flags if est.flags else '-'}")
        obs.append(o)
        if strategy == "single":
            decision, reason = o["naive_decision"], "baseline: single LiDAR width vs 0.51 m"
            sel = K.selective_decision(p, ests, st.get("status", "RELIABLE"), res)
            o["selective_rule_would_say"] = sel[0]
            break
        decision, reason, fused = K.selective_decision(p, ests, st.get("status", "RELIABLE"), res)
        if decision != "UNCERTAIN":
            break
        log(f"   -> UNCERTAIN ({reason}); choosing another view")
    r = {"doorway_id": pid, "passage_type": p["passage_type"], "support": p["count"],
         "centre_map": p["centre"], "map_width_m": p["measured_width_m"], "map_decision": p["decision"],
         "decision": decision, "reason": reason, "views": len(views),
         "lidar_widths_m": [e.width for e in ests], "fused": fused,
         "seconds": round(time.monotonic() - t0, 1), "observations": obs}
    with open(os.path.join(out, f"{pid}.json"), "w") as fh:
        fh.write(K.to_json(r))
    log(f" {pid}: {decision}  ({reason})  views {len(views)}, {r['seconds']} s")
    return r


def summarise(scene, out, passages, results, meta):
    gt = K.load_ground_truth(os.path.join(HERE, "worlds", f"scene_{scene.lower()}_ground_truth.csv"))
    used, missed = K.match_ground_truth(passages, gt, scene)
    by_id = {p["doorway_id"]: p for p in passages}
    lines, rows = [], []
    for r in results:
        p = by_id[r["doorway_id"]]
        g = p.get("gt")
        ok = K.correct(r["decision"], g["cls"]) if g else None
        lw = r["lidar_widths_m"][-1] if r["lidar_widths_m"] else None
        rows.append({"candidate": r["doorway_id"], "true_passage": g["id"] if g else "",
                     "true_width_m": g["width"] if g else "", "true_class": g["cls"] if g else "",
                     "map_width_m": round(r["map_width_m"], 3), "lidar_width_m": round(lw, 4) if lw else "",
                     "width_error_m": round(lw - g["width"], 4) if (lw and g) else "",
                     "decision": r["decision"], "views": r["views"], "seconds": r["seconds"],
                     "result": {True: "correct", False: "WRONG", None: "unresolved" if g else "not a test passage"}[ok]})
    keys = list(rows[0]) if rows else []
    with open(os.path.join(out, "summary.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for row in rows:
            fh.write(",".join(str(row[k]) for k in keys) + "\n")
    scored = [x for x in rows if x["true_passage"]]
    n_ok = sum(x["result"] == "correct" for x in scored)
    n_bad = sum(x["result"] == "WRONG" for x in scored)
    n_unres = sum(x["result"] == "unresolved" for x in scored)
    fs = sum(x["result"] == "WRONG" and x["decision"] == "CONFIRMED_SAFE" for x in scored)
    fu = sum(x["result"] == "WRONG" and x["decision"] == "CONFIRMED_UNSAFE" for x in scored)
    lines.append(f"Group 24 full-system test  Scene {scene}  strategy {meta['strategy']}  {meta['started']}")
    lines.append(f"wall time {meta['wall_time_s']} s, returned home: {meta['returned_home']}, "
                 f"observe_now: {meta['observe_now_available']}")
    if meta.get("exploration"):
        ok = sum(e["ok"] for e in meta["exploration"])
        lines.append(f"exploration goals reached: {ok}/{len(meta['exploration'])}")
    lines.append(f"test passages found: {len(used)}/{len(gt)}   missed: {', '.join(missed) or 'none'}   "
                 f"extra candidates: {sum(1 for x in rows if not x['true_passage'])}")
    lines.append(f"decisions on test passages: correct {n_ok}, wrong {n_bad} (false SAFE {fs}, false UNSAFE {fu}), "
                 f"unresolved {n_unres}; total views {sum(x['views'] for x in scored)}")
    lines.append("")
    lines.append(f"{'cand':5s} {'true':5s} {'width':>6s} {'class':7s} {'map':>6s} {'lidar':>7s} {'error':>7s} "
                 f"{'decision':24s} {'views':>5s} {'s':>6s}  result")
    for x in rows:
        lines.append(f"{x['candidate']:5s} {x['true_passage']:5s} {str(x['true_width_m']):>6s} {x['true_class']:7s} "
                     f"{x['map_width_m']:>6} {str(x['lidar_width_m']):>7s} {str(x['width_error_m']):>7s} "
                     f"{x['decision']:24s} {x['views']:>5} {x['seconds']:>6}  {x['result']}")
    text = "\n".join(lines)
    open(os.path.join(out, "summary.txt"), "w").write(text + "\n")
    with open(os.path.join(out, "summary.json"), "w") as fh:
        fh.write(K.to_json({"meta": meta, "rows": rows, "missed": missed}))
    print("\n" + text + f"\n\nResults in {out}", flush=True)


if __name__ == "__main__":
    main()
