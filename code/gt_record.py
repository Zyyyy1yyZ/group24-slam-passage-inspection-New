#!/usr/bin/env python3
"""Terminal 3: record Markov localiser vs SLAM vs Gazebo ground truth, then summarise.

Usage: python3 ~/group24_full/gt_record.py A        (or B, C)
Start it while the robot is still standing at the spawn point (before tour.py).
Stop with Ctrl+C after full_test.py has finished; it writes ~/group24_full/results/gt_<scene>_<time>/
    samples.csv   one row per localiser update
    summary.txt   the numbers for the report
    plot.png      trajectories + error with the reported 2-sigma (needs matplotlib)

Ground truth: Gazebo's own pose of the robot model, read with `gz topic -e -t /world/default/dynamic_pose/info`.
Frames: the SLAM map frame equals the robot's start pose, so the world->map transform is
taken from the first sample (robot standing still, SLAM pose = (0,0,0)).
"""
import argparse
import bisect
import csv
import json
import math
import os
import signal
import subprocess
import shutil
import sys
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

HERE = os.path.dirname(os.path.abspath(__file__))
GT_TOPIC = "/world/default/dynamic_pose/info"


def gz_cmd():
    for c in (shutil.which("gz"), "/opt/ros/jazzy/opt/gz_tools_vendor/bin/gz"):
        if c and os.path.exists(c):
            return c
    return "gz"


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def stamp(h):
    return h.stamp.sec + 1e-9 * h.stamp.nanosec


class Recorder(Node):
    def __init__(self, robot):
        super().__init__("group24_gt_recorder", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.robot = robot
        self.gt_t, self.gt_p = [], []          # world-frame ground truth history
        self.names_seen = set()
        self.status = {}
        self.status_counts = {}
        self.rows = []
        self.T = None                           # world -> map (dx, dy, dyaw about world origin)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.lock = threading.Lock()
        self.gz = subprocess.Popen([gz_cmd(), "topic", "-e", "-t", GT_TOPIC], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self.read_gz, daemon=True).start()
        self.create_subscription(PoseWithCovarianceStamped, "/markov_loc/pose", self.on_pose, 20)
        self.create_subscription(String, "/markov_loc/status", self.on_status, 20)
        self.create_timer(10.0, self.report)
        self.t_wall0 = time.time()

    # ---------------- inputs
    def read_gz(self):
        """Parse the text output of `gz topic -e` (protobuf text format, zero fields omitted)."""
        stack, cur, sec, nsec = [], None, 0, 0
        for ln in self.gz.stdout:
            t = ln.strip()
            if not t:
                continue
            if t.endswith("{"):
                stack.append(t[:-1].strip())
                if stack == ["pose"]:
                    cur = {"name": "", "position": {}, "orientation": {}}
                continue
            if t == "}":
                if stack == ["pose"] and cur is not None:
                    self.on_gt_pose(cur, sec + 1e-9 * nsec)
                    cur = None
                if stack:
                    stack.pop()
                continue
            if ":" not in t:
                if not self.gt_t and len(self.names_seen) < 5:
                    self.names_seen.add("gz says: " + t[:80])
                continue
            k, v = (x.strip() for x in t.split(":", 1))
            v = v.strip('"')
            try:
                if stack == ["header", "stamp"]:
                    if k == "sec":
                        sec, nsec = int(v), 0
                    elif k == "nsec":
                        nsec = int(v)
                elif cur is not None and stack == ["pose"] and k == "name":
                    cur["name"] = v
                elif cur is not None and len(stack) == 2 and stack[0] == "pose" and stack[1] in cur:
                    cur[stack[1]][k] = float(v)
            except ValueError:
                pass

    def on_gt_pose(self, p, t):
        name = p["name"]
        self.names_seen.add(name)
        if not (name == self.robot or (self.robot == "auto" and ("waffle" in name or "turtlebot" in name)
                                       and "::" not in name)):
            return
        if t <= 0:
            t = self.get_clock().now().nanoseconds * 1e-9
        pos, q = p["position"], p["orientation"]
        qx, qy, qz, qw = (q.get(k, 0.0) for k in ("x", "y", "z", "w"))
        if not q:
            qw = 1.0
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        with self.lock:
            if self.gt_t and t <= self.gt_t[-1]:
                return
            self.gt_t.append(t)
            self.gt_p.append((pos.get("x", 0.0), pos.get("y", 0.0), yaw))

    def on_status(self, msg):
        try:
            self.status = json.loads(msg.data)
        except ValueError:
            return

    def gt_at(self, t):
        with self.lock:
            return self._gt_at(t)

    def _gt_at(self, t):
        if len(self.gt_t) < 2:
            return None
        i = bisect.bisect_left(self.gt_t, t)
        if i <= 0 or i >= len(self.gt_t):
            if abs(self.gt_t[-1] - t) < 0.2:
                return self.gt_p[-1]
            return None
        t0, t1 = self.gt_t[i - 1], self.gt_t[i]
        a = (t - t0) / max(t1 - t0, 1e-9)
        p0, p1 = self.gt_p[i - 1], self.gt_p[i]
        return (p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1]),
                wrap(p0[2] + a * wrap(p1[2] - p0[2])))

    def slam_at(self, t):
        for when in (Time(seconds=t), Time()):
            try:
                tr = self.tf.lookup_transform("map", "base_link", when)
                p = tr.transform.translation
                return (p.x, p.y, yaw_of(tr.transform.rotation))
            except Exception:  # noqa: BLE001 - TF not available at that time
                continue
        return None

    def to_map(self, g):
        dx, dy, dth = self.T
        c, s = math.cos(dth), math.sin(dth)
        return (c * g[0] - s * g[1] + dx, s * g[0] + c * g[1] + dy, wrap(g[2] + dth))

    def on_pose(self, msg):
        t = stamp(msg.header)
        g = self.gt_at(t)
        sl = self.slam_at(t)
        if g is None or sl is None:
            return
        if self.T is None:          # align world -> map once, at the start
            dth = wrap(sl[2] - g[2])
            c, s = math.cos(dth), math.sin(dth)
            self.T = (sl[0] - (c * g[0] - s * g[1]), sl[1] - (s * g[0] + c * g[1]), dth)
            self.get_logger().info(
                f"Aligned: map = R({math.degrees(dth):.1f} deg) * world + ({self.T[0]:.3f}, {self.T[1]:.3f})")
        gm = self.to_map(g)
        p = msg.pose.pose
        mk = (p.position.x, p.position.y, yaw_of(p.orientation))
        cv = msg.pose.covariance
        st = self.status.get("status", "?")
        self.status_counts[st] = self.status_counts.get(st, 0) + 1
        self.rows.append(dict(
            t=round(t, 3), gt_x=gm[0], gt_y=gm[1], gt_yaw=gm[2],
            mk_x=mk[0], mk_y=mk[1], mk_yaw=mk[2],
            cxx=cv[0], cxy=cv[1], cyy=cv[7], cyaw=cv[35],
            slam_x=sl[0], slam_y=sl[1], slam_yaw=sl[2],
            status=st, slam_consistent=self.status.get("slam_consistent"),
            err_mk=math.hypot(mk[0] - gm[0], mk[1] - gm[1]),
            err_slam=math.hypot(sl[0] - gm[0], sl[1] - gm[1]),
            yaw_err_mk_deg=math.degrees(wrap(mk[2] - gm[2])),
        ))

    def report(self):
        if not self.gt_t:
            self.get_logger().warn(
                "No ground truth yet. Names seen on the Gazebo pose topic: "
                f"{sorted(self.names_seen)[:15] or 'none (is Gazebo running?)'}")
            return
        if not self.rows:
            self.get_logger().warn("Ground truth OK, waiting for /markov_loc/pose and TF map->base_link ...")
            return
        r = self.rows[-1]
        self.get_logger().info(
            f"{len(self.rows)} samples | now: Markov err {100 * r['err_mk']:.1f} cm, "
            f"SLAM err {100 * r['err_slam']:.1f} cm, status {r['status']}")


def summarise(rows, out, scene, T, counts):
    def stats(e):
        e = np.asarray(e)
        return (f"mean {100 * e.mean():.1f} cm, RMSE {100 * math.sqrt((e ** 2).mean()):.1f} cm, "
                f"median {100 * np.median(e):.1f} cm, 95% {100 * np.percentile(e, 95):.1f} cm, "
                f"max {100 * e.max():.1f} cm")

    em = [r["err_mk"] for r in rows]
    es = [r["err_slam"] for r in rows]
    ey = np.abs([r["yaw_err_mk_deg"] for r in rows])
    inside, sx = 0, []
    for r in rows:
        S = np.array([[r["cxx"], r["cxy"]], [r["cxy"], r["cyy"]]]) + 1e-8 * np.eye(2)
        e = np.array([r["mk_x"] - r["gt_x"], r["mk_y"] - r["gt_y"]])
        inside += float(e @ np.linalg.solve(S, e)) <= 5.991       # 95 % chi-square, 2 dof
        sx.append(math.sqrt(max((r["cxx"] + r["cyy"]) / 2, 0)))
    yaw_in = sum(abs(r["yaw_err_mk_deg"]) <= 2 * math.degrees(math.sqrt(max(r["cyaw"], 1e-12)))
                 for r in rows)
    path = sum(math.hypot(b["gt_x"] - a["gt_x"], b["gt_y"] - a["gt_y"]) for a, b in zip(rows, rows[1:]))
    dur = rows[-1]["t"] - rows[0]["t"]
    big = sum(e > 0.15 for e in em)
    lines = [
        f"Group 24 / Member 2 - Gazebo ground-truth test, Scene {scene}",
        f"written {time.strftime('%Y-%m-%d %H:%M')}",
        f"samples {len(rows)}  sim time {dur:.0f} s  path {path:.1f} m  "
        f"update rate {len(rows) / max(dur, 1e-9):.2f} Hz",
        f"world->map: yaw {math.degrees(T[2]):.2f} deg, shift ({T[0]:.3f}, {T[1]:.3f}) m",
        "",
        f"Markov position error vs ground truth : {stats(em)}",
        f"SLAM   position error vs ground truth : {stats(es)}",
        f"Markov heading error                  : mean {ey.mean():.2f} deg, max {ey.max():.2f} deg",
        f"Reported sigma_xy                     : median {100 * np.median(sx):.1f} cm",
        f"Error inside reported 95% ellipse     : {100 * inside / len(rows):.1f} %   (ideal >= 95 %)",
        f"Heading inside reported 2 sigma       : {100 * yaw_in / len(rows):.1f} %",
        f"Updates with error > 15 cm            : {big}",
        f"Status counts                         : {counts}",
    ]
    if big:
        flagged = sum(r["status"] != "RELIABLE" for r in rows if r["err_mk"] > 0.15)
        lines.append(f"  of those flagged non-RELIABLE      : {flagged}/{big}")
    txt = "\n".join(lines)
    open(os.path.join(out, "summary.txt"), "w").write(txt + "\n")
    print("\n" + txt)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        for k, lab, c, lw in (("gt", "Ground truth", "#222222", 2.0), ("slam", "SLAM", "#2a7fd4", 1.2),
                              ("mk", "Markov", "#e8590c", 1.2)):
            ax[0].plot([r[k + "_x"] for r in rows], [r[k + "_y"] for r in rows], color=c, lw=lw, label=lab)
        ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m] (map)"); ax[0].set_ylabel("y [m]")
        ax[0].legend(frameon=False); ax[0].set_title(f"Scene {scene}: trajectories")
        t0 = rows[0]["t"]
        tt = [r["t"] - t0 for r in rows]
        ax[1].fill_between(tt, 0, [200 * s for s in sx], color="#e8590c", alpha=0.15, lw=0,
                           label="Markov reported 2σ")
        ax[1].plot(tt, [100 * e for e in em], color="#e8590c", lw=1.2, label="Markov error")
        ax[1].plot(tt, [100 * e for e in es], color="#2a7fd4", lw=1.2, label="SLAM error")
        ax[1].set_xlabel("sim time [s]"); ax[1].set_ylabel("position error [cm]")
        ax[1].legend(frameon=False); ax[1].set_title("Error vs ground truth")
        for a in ax:
            a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(out, "plot.png"), dpi=130)
    except ImportError:
        print("(matplotlib missing - no plot)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", choices=["A", "B", "C", "a", "b", "c"])
    ap.add_argument("--robot", default="auto", help="Gazebo model name of the robot (default: auto-detect)")
    a = ap.parse_args()
    scene = a.scene.upper()
    out = os.path.join(HERE, "results", f"gt_{scene}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=True)

    rclpy.init()
    node = Recorder(a.robot)
    node.get_logger().info(f"Recording Scene {scene} -> {out}   (Ctrl+C to stop and summarise)")
    signal.signal(signal.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):  # noqa: BLE001 - Ctrl+C / external shutdown
        pass
    finally:
        os.killpg(node.gz.pid, signal.SIGTERM)
    rows = node.rows
    if rows:
        with open(os.path.join(out, "samples.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        summarise(rows, out, scene, node.T, node.status_counts)
    if node.gt_t:   # full ground-truth stream (world frame, thinned to <= 20 Hz) for offline replay
        with open(os.path.join(out, "gt_world.csv"), "w") as f:
            f.write(f"# world->map dx,dy,dyaw = {node.T}\nt,x,y,yaw\n")
            last = -1.0
            for t, p in zip(node.gt_t, node.gt_p):
                if t - last >= 0.05:
                    f.write(f"{t:.3f},{p[0]:.4f},{p[1]:.4f},{p[2]:.5f}\n")
                    last = t
        print(f"\nResults in {out}\nUpload summary.txt, plot.png and samples.csv to Claude.")
    else:
        print("No samples recorded. Gazebo pose names seen:", sorted(node.names_seen)[:20])
    try:
        node.destroy_node(); rclpy.shutdown()
    except Exception:  # noqa: BLE001
        pass
    sys.exit(0)


if __name__ == "__main__":
    main()
