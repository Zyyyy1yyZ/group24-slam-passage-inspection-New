"""Scene B validation (Member 1's threshold-door scene, observation_02 run).

    python -m sim.run_scene_b            # all parts, about 5 minutes
    python -m sim.run_scene_b SB1 SB3    # selected parts

Scene B (world frame): divider at x = 0 with two doors
    B1 at y = -1.25, clear width 0.46 m  (ground truth: unsafe)
    B2 at y = +1.25, clear width 0.56 m  (ground truth: safe)
    safety threshold 0.51 m (TurtleBot3 Waffle width 0.31 m + 2 x 0.10 m)
Member 1's route (map frame): start (0, 0) -> B1 observation (1.0, -1.25) ->
B2 observation (1.0, 1.25) -> start; then B2 crossing to (2.8, 1.25) and back.

The simulator ray-casts the true walls from Member 1's SDF; the localiser uses
Member 1's real SLAM maps (map.yaml after the observation route,
map_after_B2_crossing.yaml after the crossing).
"""
from __future__ import annotations

import json
import os
import sys
import time
from math import atan2, hypot, pi

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from markov_loc.grid_map import GridMap
from markov_loc.localiser import MarkovLocaliser, LocaliserConfig, wrap
from markov_loc.uncertainty import summarise, RELIABLE, DEGRADED, AMBIGUOUS, LOST
from markov_loc.measurement import (width_from_scan_points, width_from_map, fuse, decide, DecisionPolicy,
                                    CONFIRMED_SAFE, CONFIRMED_UNSAFE, UNCERTAIN, door_search_band,
                                    association_check)
from markov_loc.localisability import score_viewpoints
from sim.scene_a import Lidar, OdomNoise, make_odometry
from sim.scenes import walls_from_sdf, boxes_in_map, fit_map_from_world, drive_route, lidar_pose
from sim.runner import run
from sim.run_experiments import C, INK, INK2, STATUS_COL, HARD_ODOM

DATA = os.path.join(ROOT, "data", "scene_b")
RES = os.path.join(ROOT, "results", "scene_b")
os.makedirs(RES, exist_ok=True)
MAP_ROUTE = GridMap.from_yaml(os.path.join(DATA, "map.yaml"))
MAP_FULL = GridMap.from_yaml(os.path.join(DATA, "map_after_B2_crossing.yaml"))
WALLS = walls_from_sdf(os.path.join(DATA, "scene_b_threshold_doors.sdf.xacro"))
THRESHOLD = 0.51
DOORS_WORLD = {"B1": (0.0, -1.25, 0.46), "B2": (0.0, 1.25, 0.56)}
WAFFLE_LIDAR_X = -0.064                     # TurtleBot3 Waffle: base_scan 6.4 cm behind base_link
NAV2_XY_TOL, NAV2_YAW_TOL = 0.25, 0.25      # from nav2_scene_b.yaml (goal checker)
CFG = LocaliserConfig(lidar_x=WAFFLE_LIDAR_X)

ROUTE1 = [(1.0, -1.25, 0.0), (1.0, 1.25, 0.0), (0.0, 0.0, 0.0)]                       # observation route
ROUTE2 = [(1.0, 1.25, 0.0), (2.8, 1.25, 0.0), (1.0, 1.25, pi), (0.0, 0.0, 0.0)]       # B2 crossing and back
SUMMARY = {}

_offset = None


def offset():
    """map = world + offset, fitted by scan matching on the full map."""
    global _offset
    if _offset is None:
        _offset, info = fit_map_from_world(MAP_FULL, WALLS, near_origin=1.7)
        # the far room may be drawn shifted (SLAM drift after the crossing); measure it,
        # because every map-frame estimate there inherits that map error
        room2, info2 = fit_map_from_world(MAP_FULL, WALLS, guess=_offset, n_poses=60, seed=1,
                                          near_origin=1.2, near_point=(3.9, 0.0))
        SUMMARY["map_from_world_offset"] = dict(dx=_offset[0], dy=_offset[1], **info,
                                                fitted_near="start (map origin), radius 1.7 m",
                                                room2_offset=room2,
                                                room2_shift_vs_room1_m=[room2[0] - _offset[0], room2[1] - _offset[1]])
    return _offset


def boxes():
    return boxes_in_map(WALLS, offset())


def door_map(name):
    x, y, w = DOORS_WORLD[name]
    dx, dy = offset()
    return np.array([x + dx, y + dy]), w


def show_map(ax, grid):
    img = np.where(grid.occupied, 0.15, np.where(grid.free, 1.0, 0.8))
    ext = (grid.origin[0], grid.origin[0] + grid.width * grid.resolution,
           grid.origin[1], grid.origin[1] + grid.height * grid.resolution)
    ax.imshow(img, origin="lower", cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="nearest")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x [m] (map frame)")
    ax.set_ylabel("y [m]")


# ===================================================================== SB1
def run_route(seed, grid, goals, start=(0.0, 0.0, 0.0), init="tracking"):
    rng = np.random.default_rng(seed)
    true, reached = drive_route(goals, start)
    od = make_odometry(true, HARD_ODOM, rng)
    loc = MarkovLocaliser(grid, LocaliserConfig(lidar_x=WAFFLE_LIDAR_X))
    if init == "tracking":
        loc.reset_gaussian(*start, 0.10, np.deg2rad(10))
    lid, bx = Lidar(), boxes()

    def scan_fn(i, tp):
        return lid.scan(bx, lidar_pose(tp[i], WAFFLE_LIDAR_X), rng), lid.angles
    log = run(loc, true, od, scan_fn)
    return loc, log, true, od, reached


def at_goals(log, reached):
    """Filter output at the last update before each goal was reached."""
    t = np.array(log.t)
    out = []
    for g in reached:
        k = int(np.searchsorted(t, g, side="right") - 1)
        s = log.summaries[k]
        tp = log.true[k]
        out.append(dict(pos_err_m=float(hypot(s.x - tp[0], s.y - tp[1])),
                        heading_err_deg=float(np.rad2deg(abs(wrap(s.theta - tp[2])))),
                        sigma_xy_m=float(s.sigma_xy), sigma_theta_deg=float(np.rad2deg(s.sigma_theta)),
                        status=s.status))
    return out


def sb1_tracking():
    rows = {}
    keep = {}
    for name, grid, goals, labels in (("route1_observation", MAP_ROUTE, ROUTE1, ["B1 obs", "B2 obs", "start"]),
                                      ("route2_B2_crossing", MAP_FULL, ROUTE2,
                                       ["B2 obs", "crossed B2", "back at B2 obs", "start"])):
        errs, ths, inside, odo, ms, statuses, goals_out = [], [], [], [], [], [], []
        for seed in range(5):
            loc, log, true, od, reached = run_route(300 + seed, grid, goals)
            A = log.arrays()
            sig = np.array([s.sigma_xy for s in log.summaries])
            errs.append(A["pos_err"]); ths.append(A["th_err"]); inside.append(A["pos_err"] <= 2 * sig)
            odo.append(np.hypot(A["odom_only"][:, 0] - A["true"][:, 0], A["odom_only"][:, 1] - A["true"][:, 1]))
            ms.append(A["update_ms"]); statuses += [s.status for s in log.summaries]
            goals_out.append(at_goals(log, reached))
            if seed == 0:
                keep[name] = (log, true, grid, sig)
        e = np.concatenate(errs)
        room2 = {}
        if name == "route2_B2_crossing":
            # in the far room the SLAM map itself is shifted; compare there against the
            # map-consistent truth (truth + measured room-2 map shift) as well
            sh = np.array(SUMMARY["map_from_world_offset"]["room2_shift_vs_room1_m"])
            raw, cor = [], []
            for seed in range(5):
                _l, lg, _t, _o, _r = run_route(300 + seed, grid, goals)
                A = lg.arrays()
                inr2 = A["true"][:, 0] > offset()[0] + 0.15
                d = A["est"][inr2, :2] - A["true"][inr2, :2]
                raw.append(np.hypot(d[:, 0], d[:, 1]))
                cor.append(np.hypot(d[:, 0] - sh[0], d[:, 1] - sh[1]))
            raw, cor = np.concatenate(raw), np.concatenate(cor)
            room2 = dict(updates_in_room2=int(raw.size), map_shift_m=sh.tolist(),
                         rmse_vs_world_m=float(np.sqrt(np.mean(raw ** 2))),
                         rmse_vs_map_consistent_truth_m=float(np.sqrt(np.mean(cor ** 2))))
        per_goal = {}
        for gi, lab in enumerate(labels):
            g = [go[gi] for go in goals_out]
            per_goal[lab] = dict(pos_err_mean_m=float(np.mean([x["pos_err_m"] for x in g])),
                                 pos_err_max_m=float(np.max([x["pos_err_m"] for x in g])),
                                 heading_err_mean_deg=float(np.mean([x["heading_err_deg"] for x in g])),
                                 sigma_xy_mean_m=float(np.mean([x["sigma_xy_m"] for x in g])),
                                 status=sorted(set(x["status"] for x in g)))
        rows[name] = dict(
            runs=5, updates=int(e.size), pos_rmse_m=float(np.sqrt(np.mean(e ** 2))),
            pos_p95_m=float(np.percentile(e, 95)), pos_max_m=float(e.max()),
            heading_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(np.concatenate(ths) ** 2)))),
            frac_within_2sigma=float(np.concatenate(inside).mean()),
            odom_only_max_err_m=float(np.max(np.concatenate(odo))),
            update_ms_mean=float(np.mean(np.concatenate(ms))),
            status_counts={k: statuses.count(k) for k in (RELIABLE, DEGRADED, AMBIGUOUS, LOST)},
            at_goals=per_goal, room2_check=room2)
        print("  ", name, {k: v for k, v in rows[name].items() if k != "at_goals"})
        for k, v in per_goal.items():
            print("      ", k, v)
    SUMMARY["SB1_tracking"] = rows

    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6), gridspec_kw={"width_ratios": [1.45, 1]})
    for r, name in enumerate(("route1_observation", "route2_B2_crossing")):
        log, true, grid, sig = keep[name]
        A = log.arrays()
        ax, bx = axs[r]
        show_map(ax, grid)
        ax.plot(A["true"][:, 0], A["true"][:, 1], color=INK, lw=1.2, label="ground truth")
        ax.plot(A["odom_only"][:, 0], A["odom_only"][:, 1], color=C[1], lw=1.3, ls="--", label="odometry only")
        ax.plot(A["est"][:, 0], A["est"][:, 1], color=C[0], lw=1.6, label="Markov estimate")
        for dn in ("B1", "B2"):
            c, w = door_map(dn)
            ax.plot([c[0], c[0]], [c[1] - w / 2, c[1] + w / 2], color=C[3], lw=3)
            ax.text(c[0] + 0.12, c[1], dn, color=INK, fontsize=8, va="center")
        ax.set_title(("Route 1: observation route (map.yaml)" if r == 0 else
                      "Route 2: B2 crossing and back (map_after_B2_crossing.yaml)"), loc="left", fontsize=9, color=INK)
        if r == 0:
            ax.legend(loc="lower right", fontsize=7)
        n = np.arange(len(A["pos_err"]))
        bx.fill_between(n, 0, 2 * sig, color=C[0], alpha=0.18, lw=0, label="reported 2σ")
        bx.plot(n, A["pos_err"], color=C[0], label="Markov error")
        odo = np.hypot(A["odom_only"][:, 0] - A["true"][:, 0], A["odom_only"][:, 1] - A["true"][:, 1])
        bx.plot(n, odo, color=C[1], ls="--", label="odometry-only error")
        bx.set_ylabel("position error [m]")
        bx.set_xlabel("filter update")
        if r == 0:
            bx.legend(loc="upper left", fontsize=7)
        else:
            inr2 = A["true"][:, 0] > offset()[0] + 0.15
            idx = np.where(inr2)[0]
            if idx.size:
                bx.axvspan(idx[0], idx[-1], color=INK2, alpha=0.08, lw=0)
                bx.text((idx[0] + idx[-1]) / 2, bx.get_ylim()[1] * 0.97,
                        "in room 2: the SLAM map\nitself is shifted ~5.7 cm", ha="center", va="top",
                        fontsize=7, color=INK2)
    fig.suptitle("SB1  Localisation along Member 1's Scene B routes (Waffle, noisy odometry, real SLAM maps)",
                 x=0.01, y=1.0, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "SB1_route_tracking.png"))
    plt.close(fig)


# ===================================================================== SB2
def sb2_ambiguity():
    """Is Scene B still (almost) point-symmetric, like Scene A?"""
    out = {}
    lid, bx = Lidar(sigma=0.0), boxes()
    cx, cy = offset()                       # world origin = centre of symmetry, in the map frame
    loc = MarkovLocaliser(MAP_FULL, CFG)
    for name, pose in (("start", (0.0, 0.0, 0.0)), ("B1 observation", (1.0, -1.25, 0.0)),
                       ("B2 observation", (1.0, 1.25, 0.0))):
        twin = (2 * cx - pose[0], 2 * cy - pose[1], float(wrap(pose[2] + pi)))
        r = lid.scan(bx, lidar_pose(pose, WAFFLE_LIDAR_X), np.random.default_rng(0))
        ll = loc.scan_log_likelihood(r, lid.angles)

        def best_near(p, rad=0.15, dth=np.deg2rad(8)):
            d = np.hypot(loc.xs[None, :] - p[0], loc.ys[:, None] - p[1]) <= rad
            a = np.abs(wrap(loc.thetas - p[2])) <= dth
            m = np.where(a[:, None, None] & d[None], ll, -np.inf)
            return float(m.max())
        lt, lw = best_near(pose), best_near(twin)
        out[name] = dict(loglik_true=lt, loglik_twin=lw, margin_untempered=lt - lw,
                         margin_tempered=(lt - lw) * CFG.likelihood_weight)
    # global localisation from a uniform prior along route 1
    loc, log, true, od, reached = run_route(77, MAP_FULL, ROUTE1, init="uniform")
    st = [s.status for s in log.summaries]
    first_ok = next((i for i, s in enumerate(log.summaries) if s.status == RELIABLE and log.pos_err[i] < 0.2), None)
    wrong_reliable = int(sum(1 for i, s in enumerate(log.summaries) if s.status == RELIABLE and log.pos_err[i] > 0.5))
    out["global_from_uniform"] = dict(first_status=st[:6], first_correct_reliable_update=first_ok,
                                      reliable_but_wrong_updates=wrong_reliable, updates=len(st))
    SUMMARY["SB2_ambiguity"] = out
    print("  ", json.dumps(out, indent=1, default=float)[:1500])


# ===================================================================== SB3
def gap_in_map(grid, centre, half_span=0.5):
    """Clear width read off the occupancy grid: narrowest free gap around ``centre``
    across the divider's columns (what a map-based estimator sees)."""
    res = grid.resolution
    best = None
    for col in range(grid.width):
        x = grid.origin[0] + (col + 0.5) * res
        if abs(x - centre[0]) > 0.10:
            continue
        rows = np.arange(grid.height)
        ys = grid.origin[1] + (rows + 0.5) * res
        occ = grid.occupied[:, col]
        if occ.sum() < 0.5 * (grid.height * 0.5):
            continue                                        # not a divider column
        below = rows[(ys < centre[1]) & occ]
        above = rows[(ys > centre[1]) & occ]
        if below.size == 0 or above.size == 0:
            continue
        w = (above.min() - below.max() - 1) * res
        if best is None or w < best[0]:
            best = (w, x)
    return best


def measure_scan_width(bx, true_base, est_base, door_c, rng, lid, band=0.12, checks=False):
    """Reference same-scan width: closest pair of LiDAR points across the door line.

    The scan comes from the TRUE sensor pose; points are placed in the map with the
    ESTIMATED pose (that is all the robot knows) only to pick the points near the door.
    """
    sp = lidar_pose(true_base, WAFFLE_LIDAR_X)
    r = lid.scan(bx, sp, rng)
    a = lid.angles
    ok = np.isfinite(r)
    pr = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], 1)       # sensor frame
    ep = lidar_pose(est_base, WAFFLE_LIDAR_X)
    c, s = np.cos(ep[2]), np.sin(ep[2])
    pm = np.stack([ep[0] + c * pr[:, 0] - s * pr[:, 1], ep[1] + s * pr[:, 0] + c * pr[:, 1]], 1)
    split = door_c[1]
    if checks:
        # robust split: the opening is the largest gap between consecutive points along
        # the door line, searched around the expected centre (it may be off by the pose error)
        reach = 0.6 + (band - 0.105)                 # grow the search with the window
        near = (np.abs(pm[:, 0] - door_c[0]) <= band) & (np.abs(pm[:, 1] - door_c[1]) <= reach)
        ys = np.sort(pm[near, 1])
        if ys.size >= 2:
            gaps = np.diff(ys)
            mids = (ys[1:] + ys[:-1]) / 2
            okg = np.abs(mids - door_c[1]) <= (band - 0.075) + 0.25
            if okg.any():
                k = np.argmax(np.where(okg, gaps, -1))
                split = mids[k]
    else:
        near = (np.abs(pm[:, 0] - door_c[0]) <= band) & (np.abs(pm[:, 1] - door_c[1]) <= 0.6)
    up = np.where(near & (pm[:, 1] > split))[0]
    dn = np.where(near & (pm[:, 1] < split))[0]
    if up.size == 0 or dn.size == 0:
        return None
    D = np.linalg.norm(pr[up][:, None] - pr[dn][None], axis=2)
    iu, idn = np.unravel_index(np.argmin(D), D.shape)
    est = width_from_scan_points(pr[up[iu]], pr[dn[idn]], sigma_range=lid.sigma, beam_step=2 * pi / lid.n_beams)
    if checks:
        est.flags += association_check(pm[up[iu]], pm[dn[idn]], door_axis=(0.0, 1.0))
    return est


def sb3_widths():
    policy = DecisionPolicy(THRESHOLD)
    out = {"threshold_m": THRESHOLD}
    # ---------------- (a) widths read from Member 1's two SLAM maps
    maps = {}
    for mname, grid in (("map.yaml (after observation route)", MAP_ROUTE),
                        ("map_after_B2_crossing.yaml", MAP_FULL)):
        for dn in ("B1", "B2"):
            c, true_w = door_map(dn)
            g = gap_in_map(grid, c)
            if g is None:
                continue
            raw = g[0]
            est = width_from_map(raw, grid.resolution)
            label, why = decide(est, policy)
            maps[f"{dn} | {mname}"] = dict(
                true_width_m=true_w, map_width_raw_m=round(raw, 3),
                naive_raw_says=("safe" if raw >= THRESHOLD else "unsafe"),
                corrected_width_m=round(est.width, 3), sigma_m=round(est.sigma, 4),
                uncertainty_aware_says=label, truth=("safe" if true_w >= THRESHOLD else "unsafe"))
    out["map_based"] = maps
    for k, v in maps.items():
        print("   ", k, v)

    # ---------------- (b) LiDAR widths at the observation points, with Nav2 goal tolerance
    lid, bx = Lidar(), boxes()
    rng = np.random.default_rng(11)
    loc_sigma_xy, loc_sigma_th = 0.04, np.deg2rad(1.5)       # SB1: typical sigma at the observation points
    mc = {}
    samples = {}
    combos = []
    for loc_sig in (0.04, 0.10):            # typical (SB1) and degraded localisation
        for vname, vkw in (("fixed_window", dict(band=0.12, checks=False)),
                           ("localisation_aware_window", dict(band=door_search_band(0.075, loc_sig), checks=True))):
            for d in (("B1", (1.0, -1.25, 0.0)), ("B2", (1.0, 1.25, 0.0))):
                combos.append((d, (f"{vname} | pose sigma {loc_sig:.2f} m", vkw), loc_sig))
    for (dn, obs), (vname, vkw), loc_sigma_xy in combos:
        c, true_w = door_map(dn)
        truth_safe = true_w >= THRESHOLD
        st = dict(trials=0, naive_false_safe=0, naive_false_unsafe=0, aware_false_safe=0, aware_false_unsafe=0,
                  rescans=0, unresolved=0, extra_travel_m=0.0)
        ws, sgs, labels = [], [], []
        cand = [(x, y) for x in np.arange(0.2, c[0] - 0.35, 0.2) for y in np.arange(c[1] - 1.0, c[1] + 1.01, 0.2)]
        for t in range(300):
            rr, ang = NAV2_XY_TOL * np.sqrt(rng.random()), rng.uniform(-pi, pi)
            true_base = (obs[0] + rr * np.cos(ang), obs[1] + rr * np.sin(ang),
                         obs[2] + rng.uniform(-NAV2_YAW_TOL, NAV2_YAW_TOL))
            est_base = (true_base[0] + rng.normal(0, loc_sigma_xy), true_base[1] + rng.normal(0, loc_sigma_xy),
                        true_base[2] + rng.normal(0, loc_sigma_th))
            est = measure_scan_width(bx, true_base, est_base, c, rng, lid, **vkw)
            if est is None:
                continue
            st["trials"] += 1
            ws.append(est.width); sgs.append(est.sigma + est.overestimate_max)
            naive_safe = est.width >= THRESHOLD
            st["naive_false_safe"] += int(naive_safe and not truth_safe)
            st["naive_false_unsafe"] += int((not naive_safe) and truth_safe)
            label, _ = decide(est, policy, RELIABLE)
            if label == UNCERTAIN:
                st["rescans"] += 1
                ranked = [v for v in score_viewpoints(_LOC_FULL(),
                                                      c + [0, true_w / 2], c - [0, true_w / 2], cand,
                                                      previous_viewpoint=true_base[:2], check_localisation=False)
                          if v.feasible]
                if ranked:
                    best = min(ranked, key=lambda v: v.sigma_width + 0.02 * hypot(v.x - true_base[0], v.y - true_base[1]))
                    nb = (best.x, best.y, atan2(c[1] - best.y, c[0] - best.x))
                    eb = (nb[0] + rng.normal(0, loc_sigma_xy), nb[1] + rng.normal(0, loc_sigma_xy),
                          nb[2] + rng.normal(0, loc_sigma_th))
                    e2 = measure_scan_width(bx, nb, eb, c, rng, lid, **vkw)
                    st["extra_travel_m"] += hypot(best.x - true_base[0], best.y - true_base[1])
                    if e2 is not None:
                        label, _ = decide(fuse([est, e2]), policy, RELIABLE)
                if label == UNCERTAIN:
                    st["unresolved"] += 1
                    label = CONFIRMED_UNSAFE
            labels.append(label)
            aware_safe = label == CONFIRMED_SAFE
            st["aware_false_safe"] += int(aware_safe and not truth_safe)
            st["aware_false_unsafe"] += int((not aware_safe) and truth_safe)
        ws = np.array(ws)
        st.update(true_width_m=true_w, width_mean_m=float(ws.mean()), width_std_m=float(ws.std()),
                  width_min_m=float(ws.min()), width_max_m=float(ws.max()),
                  frac_confirmed_first_scan=float(np.mean([l != UNCERTAIN for l in labels])) if labels else None)
        mc[f"{dn} | {vname}"] = st
        samples[(dn, vname)] = ws
        print("   ", dn, vname, st)
    out["lidar_at_observation_points"] = mc
    SUMMARY["SB3_widths"] = out

    # ---------------- figure
    fig, (ax, bx_) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
    keys = list(maps)
    y = np.arange(len(keys))
    raw = [maps[k]["map_width_raw_m"] for k in keys]
    cor = [maps[k]["corrected_width_m"] for k in keys]
    sig = [maps[k]["sigma_m"] for k in keys]
    tru = [maps[k]["true_width_m"] for k in keys]
    ax.scatter(raw, y + 0.12, color=C[1], s=40, label="raw map width", zorder=3)
    ax.errorbar(cor, y - 0.12, xerr=[2 * s for s in sig], fmt="o", color=C[0], ms=6, capsize=3,
                label="corrected ± 2σ", zorder=3)
    ax.scatter(tru, y, marker="|", s=300, color=INK, label="ground truth", zorder=4)
    ax.axvline(THRESHOLD, color=C[3], lw=1.5, ls="--")
    ax.text(THRESHOLD + 0.003, 1.5, "threshold\n0.51 m", color=INK2, fontsize=8, va="center")
    ax.set_yticks(y, [k.replace(" | ", "\n") for k in keys], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("clear width [m]")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7)
    ax.set_title("widths read from Member 1's SLAM maps", loc="left", fontsize=9, color=INK, pad=14)
    for i, dn in enumerate(("B1", "B2")):
        ws = samples[(dn, "localisation_aware_window | pose sigma 0.04 m")]
        bx_.hist(ws, bins=25, color=C[i], alpha=0.75, label=f"{dn} (true {DOORS_WORLD[dn][2]:.2f} m)")
        bx_.axvline(DOORS_WORLD[dn][2], color=C[i], lw=1.2)
    bx_.axvline(THRESHOLD, color=C[3], lw=1.5, ls="--")
    bx_.set_xlabel("single-scan LiDAR width [m]")
    bx_.set_ylabel("trials")
    bx_.legend(loc="upper center", fontsize=7)
    bx_.set_title("LiDAR at the observation points (300 stops within Nav2 tolerance,\nlocalisation-aware window)", loc="left", fontsize=9,
                  color=INK)
    fig.suptitle("SB3  B1 / B2 width estimates against the 0.51 m threshold", x=0.01, y=1.08, ha="left", color=INK)
    fig.savefig(os.path.join(RES, "SB3_width_decisions.png"), bbox_inches="tight")
    plt.close(fig)


_loc_full_cache = None


def _LOC_FULL():
    global _loc_full_cache
    if _loc_full_cache is None:
        _loc_full_cache = MarkovLocaliser(MAP_FULL, CFG)
    return _loc_full_cache


# ===================================================================== SB4
def sb4_viewpoints():
    """Rank observation viewpoints for B1 and B2 (localisation quality included)."""
    loc = _LOC_FULL()
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, dn, m1 in ((axs[0], "B1", (1.0, -1.25)), (axs[1], "B2", (1.0, 1.25))):
        c, w = door_map(dn)
        ja, jb = c + [0, w / 2], c - [0, w / 2]
        cand = [(round(x, 2), round(y, 2)) for x in np.arange(-1.6, c[0] - 0.3, 0.2)
                for y in np.arange(-2.2, 2.25, 0.2)]
        cand.append(m1)
        sc = score_viewpoints(loc, ja, jb, cand, check_localisation=True)
        feas = [v for v in sc if v.feasible]
        costs = np.array([v.cost for v in feas])
        m1v = next(v for v in sc if abs(v.x - m1[0]) < 1e-6 and abs(v.y - m1[1]) < 1e-6)
        rank = int(np.sum(costs < m1v.cost)) + 1 if m1v.feasible else None
        best = feas[0]
        out[dn] = dict(feasible=len(feas), member1_point=m1, member1_feasible=m1v.feasible,
                       member1_rank=rank, member1_predicted_width_error_m=m1v.sigma_width,
                       member1_predicted_pose_sigma_m=m1v.sigma_pose,
                       best_point=(best.x, best.y), best_predicted_width_error_m=best.sigma_width,
                       best_predicted_pose_sigma_m=best.sigma_pose)
        show_map(ax, MAP_FULL)
        s_ = ax.scatter([v.x for v in feas], [v.y for v in feas], c=costs, cmap="Blues_r", s=30, marker="s",
                        vmin=costs.min(), vmax=np.percentile(costs, 90))
        ax.plot([c[0], c[0]], [c[1] - w / 2, c[1] + w / 2], color=C[1], lw=3)
        ax.scatter([m1[0]], [m1[1]], marker="*", s=160, color=C[3], edgecolors=INK, linewidths=0.6,
                   label=f"Member 1's point (rank {rank}/{len(feas)})", zorder=4)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7)
        fig.colorbar(s_, ax=ax, shrink=0.8).set_label("viewpoint cost (lower = better)")
        ax.set_xlim(-2.0, c[0] + 0.3)
        ax.set_title(f"{dn}: where to measure from", loc="left", fontsize=9, color=INK)
    fig.suptitle("SB4  Viewpoint ranking: predicted width error + localisation quality", x=0.01, y=1.02,
                 ha="left", color=INK)
    fig.savefig(os.path.join(RES, "SB4_viewpoints.png"), bbox_inches="tight")
    plt.close(fig)
    SUMMARY["SB4_viewpoints"] = out
    print("  ", json.dumps(out, default=float))


PARTS = {"SB1": sb1_tracking, "SB2": sb2_ambiguity, "SB3": sb3_widths, "SB4": sb4_viewpoints}

if __name__ == "__main__":
    names = sys.argv[1:] or list(PARTS)
    path = os.path.join(RES, "scene_b_summary.json")
    if os.path.exists(path):
        SUMMARY.update(json.load(open(path)))
    offset()
    print("map = world +", np.round(offset(), 3))
    for n in names:
        print(f"[{n}]")
        t0 = time.time()
        PARTS[n]()
        print(f"   done in {time.time() - t0:.0f}s")
        with open(path, "w") as fh:
            json.dump(SUMMARY, fh, indent=2, default=float)
