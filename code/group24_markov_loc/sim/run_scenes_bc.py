"""Localisation + passage checks on Member 1's autonomous runs (Scene B and Scene C).

    python -m sim.run_scenes_bc               # both scenes, about 6 minutes
    python -m sim.run_scenes_bc scene_c       # one scene

For each scene:
  1. fit map = world + offset near the start (map origin);
  2. read every ground-truth passage off the final SLAM map (width, naive and
     uncertainty-aware decisions) - the same numbers a map-based classifier sees;
  3. rebuild the robot's route from Member 1's goal log (events.tsv / explore.log),
     joining goals with A* paths on the final map (robot radius 0.22 m, like Nav2),
     and report whether any path squeezes through an UNSAFE passage;
  4. run the Markov localiser along that route (3 runs, noisy odometry, Waffle
     LiDAR) against the true walls and report accuracy, calibration and status.
"""
from __future__ import annotations

import csv
import glob
import heapq
import json
import os
import re
import sys
import time
from math import atan2, hypot, pi

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from markov_loc.grid_map import GridMap
from markov_loc.localiser import MarkovLocaliser, LocaliserConfig, wrap
from markov_loc.uncertainty import RELIABLE, DEGRADED, AMBIGUOUS, LOST
from markov_loc.measurement import width_from_map, decide, DecisionPolicy
from sim.scene_a import Lidar, make_odometry
from sim.scenes import walls_from_sdf, boxes_in_map, fit_map_from_world, drive_route, lidar_pose
from sim.runner import run
from sim.run_experiments import C, INK, INK2, STATUS_COL, HARD_ODOM

WAFFLE_LIDAR_X = -0.064
ROBOT_RADIUS = 0.22          # Nav2 robot_radius in Member 1's configuration
THRESHOLD = 0.51
SCENES = {
    "scene_b": dict(dir="scene_b_auto", guess=(2.0, 0.0), goals="explore.log",
                    title="Scene B (autonomous run 01, 12 goals)"),
    "scene_c": dict(dir="scene_c", guess=(4.0, 3.0), goals="events.tsv",
                    title="Scene C (autonomous run 2026-11-23, 38 goals)"),
}
RES_DIR = os.path.join(ROOT, "results", "scenes_bc")
os.makedirs(RES_DIR, exist_ok=True)


# ----------------------------------------------------------------- loading
def load_scene(key):
    sc = SCENES[key]
    d = os.path.join(ROOT, "data", sc["dir"])
    grid = GridMap.from_yaml(os.path.join(d, "map.yaml"))
    walls = walls_from_sdf(glob.glob(os.path.join(d, "*.sdf.xacro"))[0])
    rows = list(csv.DictReader(open(glob.glob(os.path.join(d, "*ground_truth.csv"))[0])))
    off, info = fit_map_from_world(grid, walls, guess=sc["guess"], search=0.15, near_origin=1.7)
    goals = read_goals(os.path.join(d, sc["goals"]))
    base = {k: v for k, v in sc.items() if k != "goals"}
    return dict(key=key, grid=grid, walls=walls, gt=rows, offset=off, fit=info, goals=goals, **base)


def read_goals(path):
    pts = []
    if path.endswith(".tsv"):
        for r in csv.DictReader(open(path), delimiter="\t"):
            if r["result"] == "succeeded":
                pts.append((float(r["x"]), float(r["y"]), r["phase"]))
    else:
        txt = open(path).read()
        for m in re.finditer(r"Selected: x=(-?[\d.]+), y=(-?[\d.]+)", txt):
            pts.append((float(m.group(1)), float(m.group(2)), "explore"))
        if "Return to start succeeded" in txt:
            pts.append((0.0, 0.0, "return"))
    return pts


def passage_geometry(scene, row):
    """Passage centre in the map frame and the direction along which its width is measured."""
    wx, wy = float(row["world_x_m"]), float(row["world_y_m"])
    c = np.array([wx + scene["offset"][0], wy + scene["offset"][1]])
    # the wall through the passage is the wall segment closest to it -> its long axis
    best = None
    for name, cx, cy, sx, sy in scene["walls"]:
        dx = max(abs(wx - cx) - sx / 2, 0)
        dy = max(abs(wy - cy) - sy / 2, 0)
        dist = hypot(dx, dy)
        if "box" in name or "furniture" in name:
            continue
        if best is None or dist < best[0]:
            best = (dist, sx >= sy)
    along_x = best[1]
    return c, (np.array([1.0, 0.0]) if along_x else np.array([0.0, 1.0]))


def width_in_map(grid, centre, axis, max_half=1.2):
    """Narrowest run of non-occupied cells through ``centre`` along ``axis`` (x or y),
    over the cell lines that cross the wall thickness (+-0.10 m), in whole cells,
    which is what a map-based estimator counts.  Returns (width, has_unknown_cells)."""
    res = grid.resolution
    r0, c0 = grid.world_to_cell(centre[0], centre[1])
    along_x = abs(axis[0]) > 0.5
    span = int(round(0.10 / res))
    nmax = int(max_half / res)
    best, unk = None, False
    for k in range(-span, span + 1):
        r, c = (r0 + k, c0) if along_x else (r0, c0 + k)
        if not grid.in_bounds(r, c) or grid.occupied[r, c]:
            continue
        run_cells, ok = 1, True
        for sgn in (+1, -1):
            for j in range(1, nmax):
                rr, cc = (r, c + sgn * j) if along_x else (r + sgn * j, c)
                if not grid.in_bounds(rr, cc):
                    ok = False
                    break
                if grid.occupied[rr, cc]:
                    break
                if not grid.free[rr, cc]:
                    unk = True
                run_cells += 1
            else:
                ok = False
        if not ok:
            continue
        w = run_cells * res
        if best is None or w < best:
            best = w
    return best, unk


# -------------------------------------------------------------------- A*
def astar_path(grid, start, goal, radius=ROBOT_RADIUS, prefer=0.6):
    """8-connected A* over cells at least ``radius`` from occupied/unknown cells,
    with an inflation-like cost that prefers the middle of free space."""
    blocked = ~grid.free
    dist = ndimage.distance_transform_edt(~blocked) * grid.resolution
    ok = dist >= radius
    s = grid.world_to_cell(*start)
    g = grid.world_to_cell(*goal)
    s, g = (int(s[0]), int(s[1])), (int(g[0]), int(g[1]))

    def nearest_ok(rc):
        if ok[rc]:
            return rc
        rr, cc = np.nonzero(ok)
        k = np.argmin((rr - rc[0]) ** 2 + (cc - rc[1]) ** 2)
        return (int(rr[k]), int(cc[k]))
    s, g = nearest_ok(s), nearest_ok(g)
    extra = np.clip(prefer - dist, 0, None) * 4.0
    H, W = ok.shape
    openq = [(0.0, s)]
    came = {s: None}
    cost = {s: 0.0}
    steps = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    while openq:
        _, cur = heapq.heappop(openq)
        if cur == g:
            break
        for dr, dc, w in steps:
            nb = (cur[0] + dr, cur[1] + dc)
            if not (0 <= nb[0] < H and 0 <= nb[1] < W) or not ok[nb]:
                continue
            nc = cost[cur] + w * (1 + extra[nb])
            if nc < cost.get(nb, 1e18):
                cost[nb] = nc
                came[nb] = cur
                heapq.heappush(openq, (nc + hypot(nb[0] - g[0], nb[1] - g[1]), nb))
    if g not in came:
        return None
    path = []
    cur = g
    while cur is not None:
        path.append(cur)
        cur = came[cur]
    path.reverse()
    xs, ys = grid.cell_to_world(np.array([p[0] for p in path]), np.array([p[1] for p in path]))
    return np.stack([xs, ys], 1)


def route_waypoints(scene):
    grid = scene["grid"]
    pts = [(0.0, 0.0)] + [(x, y) for x, y, _ in scene["goals"]]
    wps, failed = [], 0
    for a, b in zip(pts[:-1], pts[1:]):
        p = astar_path(grid, a, b)
        if p is None:
            failed += 1
            continue
        keep = p[::6]                      # one waypoint every ~0.3 m
        if len(keep) == 0 or np.hypot(*(keep[-1] - p[-1])) > 1e-6:
            keep = np.vstack([keep, p[-1]])
        wps += [(float(x), float(y), None) for x, y in keep[1:]]
    return wps, failed


def passes_through(path_xy, centre, axis, width, slack=0.15):
    """Does the route cross the passage segment?"""
    normal = np.array([-axis[1], axis[0]])
    rel = path_xy - centre
    a = rel @ axis
    n = rel @ normal
    for i in range(len(n) - 1):
        if np.sign(n[i]) != np.sign(n[i + 1]) and n[i] != 0:
            t = n[i] / (n[i] - n[i + 1])
            if abs(a[i] + t * (a[i + 1] - a[i])) <= width / 2 + slack:
                return True
    return False


# ---------------------------------------------------------------- main run
def evaluate(key, seeds=3):
    sc = load_scene(key)
    grid, off = sc["grid"], sc["offset"]
    out = dict(title=sc["title"], map_from_world_offset=off, fit=sc["fit"])

    # 2. passages read off the final map
    policy = DecisionPolicy(THRESHOLD)
    passages = {}
    for row in sc["gt"]:
        pid = row.get("passage_id") or row.get("door_id")
        centre, axis = passage_geometry(sc, row)
        w, unk = width_in_map(grid, centre, axis)
        truth = float(row["clear_width_m"])
        rec = dict(true_width_m=truth, truth=row["expected_class"], map_centre=centre.round(3).tolist(),
                   map_width_raw_m=None if w is None else round(w, 3), unknown_cells_in_gap=unk)
        if w is not None:
            est = width_from_map(w, grid.resolution)
            label, why = decide(est, policy)
            rec.update(naive=("safe" if w >= THRESHOLD else "unsafe"), corrected_m=round(est.width, 3),
                       sigma_m=round(est.sigma, 4), uncertainty_aware=label)
        passages[pid] = rec
        sc.setdefault("passage_geo", {})[pid] = (centre, axis, truth, row["expected_class"])
    out["passages_from_map"] = passages

    # 3. route
    wps, failed = route_waypoints(sc)
    path_xy = np.array([(0.0, 0.0)] + [(x, y) for x, y, _ in wps])
    crossings = {pid: passes_through(path_xy, c, a, w) for pid, (c, a, w, _) in sc["passage_geo"].items()}
    out["route"] = dict(goals=len(sc["goals"]), astar_failed_legs=failed, length_m=float(
        np.sum(np.hypot(*np.diff(path_xy, axis=0).T))), crosses=crossings,
        unsafe_crossed=[p for p, c in crossings.items() if c and sc["passage_geo"][p][3] == "unsafe"])

    # 4. localisation along the route
    bx = boxes_in_map(sc["walls"], off)
    lid = Lidar()
    errs, sigs, sts, ths, ms, odos = [], [], [], [], [], []
    keep = None
    for seed in range(seeds):
        rng = np.random.default_rng(500 + seed)
        true, _ = drive_route(wps, (0.0, 0.0, 0.0))
        od = make_odometry(true, HARD_ODOM, rng)
        loc = MarkovLocaliser(grid, LocaliserConfig(lidar_x=WAFFLE_LIDAR_X))
        loc.reset_gaussian(0.0, 0.0, 0.0, 0.10, np.deg2rad(10))

        def scan_fn(i, tp):
            return lid.scan(bx, lidar_pose(tp[i], WAFFLE_LIDAR_X), rng), lid.angles
        log = run(loc, true, od, scan_fn)
        A = log.arrays()
        sg = np.array([s.sigma_xy for s in log.summaries])
        errs.append(A["pos_err"]); sigs.append(sg); ths.append(A["th_err"]); ms.append(A["update_ms"])
        sts += [s.status for s in log.summaries]
        odos.append(np.hypot(A["odom_only"][:, 0] - A["true"][:, 0], A["odom_only"][:, 1] - A["true"][:, 1]))
        if seed == 0:
            keep = (A, sg, [s.status for s in log.summaries])
    e, sg = np.concatenate(errs), np.concatenate(sigs)
    st = np.array(sts)
    flag = st != RELIABLE
    big = e > 0.15
    out["localisation"] = dict(
        runs=seeds, updates=int(e.size), pos_rmse_m=float(np.sqrt(np.mean(e ** 2))),
        pos_p95_m=float(np.percentile(e, 95)), pos_max_m=float(e.max()),
        heading_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(np.concatenate(ths) ** 2)))),
        frac_within_2sigma=float(np.mean(e <= 2 * sg)), sigma_median_m=float(np.median(sg)),
        odom_only_max_err_m=float(np.max(np.concatenate(odos))),
        update_ms_mean=float(np.mean(np.concatenate(ms))), update_ms_p95=float(np.percentile(np.concatenate(ms), 95)),
        status_counts={k: int(np.sum(st == k)) for k in (RELIABLE, DEGRADED, AMBIGUOUS, LOST)},
        large_error_updates=int(big.sum()),
        large_errors_flagged=float(flag[big].mean()) if big.any() else None)
    print(json.dumps({k: v for k, v in out.items() if k != "fit"}, indent=1, default=float)[:3000])

    # figure
    A, sg, stl = keep
    fig, (ax, bx_) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    img = np.where(grid.occupied, 0.15, np.where(grid.free, 1.0, 0.8))
    ext = (grid.origin[0], grid.origin[0] + grid.width * grid.resolution,
           grid.origin[1], grid.origin[1] + grid.height * grid.resolution)
    ax.imshow(img, origin="lower", cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="nearest")
    ax.plot(A["true"][:, 0], A["true"][:, 1], color=INK, lw=1.0, label="route (A* through Member 1's goals)")
    ax.plot(A["est"][:, 0], A["est"][:, 1], color=C[0], lw=1.3, label="Markov estimate")
    ax.plot(A["odom_only"][:, 0], A["odom_only"][:, 1], color=C[1], lw=1.0, ls="--", label="odometry only")
    for pid, (c, a, w, cls) in sc["passage_geo"].items():
        p0, p1 = c - a * w / 2, c + a * w / 2
        col = C[5] if cls == "safe" else "#e34948"
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=col, lw=3.5, solid_capstyle="butt")
        ax.annotate(pid, c, xytext=(5, 5), textcoords="offset points", fontsize=8, color=INK, weight="bold")
    ax.set_aspect("equal"); ax.grid(False)
    ax.set_xlabel("x [m] (map frame)"); ax.set_ylabel("y [m]")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7)
    ax.set_title("passages: green = safe, red = unsafe (ground truth)", loc="left", fontsize=9, color=INK)
    n = np.arange(len(A["pos_err"]))
    bx_.fill_between(n, 0, 2 * sg, color=C[0], alpha=0.18, lw=0, label="reported 2σ")
    bx_.plot(n, A["pos_err"], color=C[0], lw=1.2, label="Markov position error")
    odo = np.hypot(A["odom_only"][:, 0] - A["true"][:, 0], A["odom_only"][:, 1] - A["true"][:, 1])
    bx_.plot(n, odo, color=C[1], ls="--", lw=1.0, label="odometry-only error")
    bx_.set_yscale("log"); bx_.set_ylim(1e-3, max(1.0, odo.max() * 1.2))
    bx_.set_xlabel("filter update"); bx_.set_ylabel("position error [m]")
    bx_.legend(loc="upper left", fontsize=7)
    loc_o = out["localisation"]
    bx_.set_title(f"RMSE {loc_o['pos_rmse_m'] * 100:.1f} cm, {loc_o['frac_within_2sigma'] * 100:.0f} % within 2σ, "
                  f"{loc_o['status_counts']['RELIABLE'] / loc_o['updates'] * 100:.0f} % RELIABLE",
                  loc="left", fontsize=9, color=INK)
    fig.suptitle(f"{sc['title']}: Markov localisation along the reconstructed route", x=0.01, y=1.02,
                 ha="left", color=INK)
    fig.savefig(os.path.join(RES_DIR, f"{key}_localisation.png"), bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    keys = sys.argv[1:] or list(SCENES)
    path = os.path.join(RES_DIR, "scenes_bc_summary.json")
    summary = json.load(open(path)) if os.path.exists(path) else {}
    for k in keys:
        t0 = time.time()
        print(f"[{k}]")
        summary[k] = evaluate(k)
        print(f"   done in {time.time() - t0:.0f}s")
        json.dump(summary, open(path, "w"), indent=2, default=float)
