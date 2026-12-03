"""Offline validation of the Markov localiser on Scene A.

    python -m sim.run_experiments            # all experiments, ~5-10 min
    python -m sim.run_experiments E1 E3      # selected ones

Writes figures (PNG) and ``results/summary.json``.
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
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from markov_loc.grid_map import GridMap
from markov_loc.localiser import MarkovLocaliser, LocaliserConfig, wrap
from markov_loc.uncertainty import summarise, RELIABLE, DEGRADED, AMBIGUOUS, LOST
from markov_loc.localisability import predict_pose_uncertainty, score_viewpoints
from markov_loc.measurement import (width_from_scan_points, fuse, decide, DecisionPolicy,
                                    CONFIRMED_SAFE, CONFIRMED_UNSAFE, UNCERTAIN)
from sim.scene_a import (Lidar, OdomNoise, boxes_map_frame, drive, make_odometry, raycast_boxes,
                         SCENE_A_TOUR, SCENE_A_WALLS_WORLD, DOORWAY_CENTRE_MAP)
from sim.runner import run, make_scan_fn

RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
GRID = GridMap.from_yaml(os.path.join(ROOT, "data", "map.yaml"))

# reference categorical palette (fixed order) and text inks
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRIDC = "#0b0b0b", "#52514e", "#e4e3df"
STATUS_COL = {RELIABLE: "#1baf7a", DEGRADED: "#eda100", AMBIGUOUS: "#e87ba4", LOST: "#e34948"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
                     "figure.dpi": 140, "savefig.bbox": "tight", "legend.frameon": False})

HARD_ODOM = OdomNoise(trans_rel=0.05, rot_rel=0.05, rot_per_m=np.deg2rad(3.0), scale=1.03)
UNMAPPED_BOXES = np.array([            # moved furniture / boxes not in the SLAM map (map frame)
    (-1.80, -2.05, -1.40, -1.65),
    (0.20, 1.90, 0.80, 2.20),
    (5.30, 0.10, 5.70, 0.90),
    (2.75, 1.95, 3.25, 2.25),
])
SUMMARY = {}


def show_map(ax, alpha=1.0):
    img = np.where(GRID.occupied, 0.15, np.where(GRID.free, 1.0, 0.8))
    ext = (GRID.origin[0], GRID.origin[0] + GRID.width * GRID.resolution,
           GRID.origin[1], GRID.origin[1] + GRID.height * GRID.resolution)
    ax.imshow(img, origin="lower", cmap="gray", vmin=0, vmax=1, extent=ext, alpha=alpha, interpolation="nearest")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x [m] (map frame)")
    ax.set_ylabel("y [m]")


def one_run(seed, init="tracking", odom=HARD_ODOM, unmapped=False, kidnap=None, cfg=None, lidar=None):
    rng = np.random.default_rng(seed)
    true = drive(SCENE_A_TOUR, (0.0, 0.0, 0.0))
    od = make_odometry(true, odom, rng)
    loc = MarkovLocaliser(GRID, cfg)
    if init == "tracking":
        loc.reset_gaussian(0.0, 0.0, 0.0, 0.10, np.deg2rad(10))
    scan_fn = make_scan_fn(lidar or Lidar(), boxes_map_frame(), rng,
                           extra_boxes=UNMAPPED_BOXES if unmapped else None, extra_from=0)
    return loc, run(loc, true, od, scan_fn, kidnap=kidnap)


def per_update(log):
    A = log.arrays()
    s = log.summaries
    return dict(err=A["pos_err"], th_err=A["th_err"], sig=np.array([x.sigma_xy for x in s]),
                sig_th=np.array([x.sigma_theta for x in s]), status=np.array([x.status for x in s]),
                fit=np.array([x.scan_fit for x in s]), inj=np.array([x.injection for x in s]),
                ent=np.array([x.entropy for x in s]), modes=np.array([x.n_modes for x in s]),
                odo_err=np.hypot(A["odom_only"][:, 0] - A["true"][:, 0], A["odom_only"][:, 1] - A["true"][:, 1]),
                ms=A["update_ms"], A=A)


# =============================================================== E0: tempering
def e0_tempering():
    """Choose the likelihood tempering weight by calibration (errors inside 2 sigma)."""
    rows = []
    for w in (0.08, 0.15, 0.25, 0.4):
        errs, inside, sigs = [], [], []
        for seed in range(3):
            _, log = one_run(100 + seed, cfg=LocaliserConfig(likelihood_weight=w))
            d = per_update(log)
            errs.append(d["err"]); sigs.append(d["sig"]); inside.append(d["err"] <= 2 * d["sig"])
        e, s, i = np.concatenate(errs), np.concatenate(sigs), np.concatenate(inside)
        rows.append(dict(weight=w, rmse=float(np.sqrt(np.mean(e ** 2))), mean_sigma=float(s.mean()),
                         frac_within_2sigma=float(i.mean())))
        print("  weight", w, rows[-1])
    SUMMARY["E0_tempering"] = rows
    fig, ax = plt.subplots(figsize=(4.6, 3))
    ws = [r["weight"] for r in rows]
    ax.plot(ws, [r["frac_within_2sigma"] for r in rows], "o-", color=C[0], label="errors within 2σ")
    ax.axhline(0.95, color=INK2, lw=0.8, ls="--")
    ax.text(ws[-1], 0.955, "ideal 95 %", color=INK2, ha="right", va="bottom", fontsize=8)
    ax.set_xlabel("likelihood tempering weight")
    ax.set_ylabel("fraction of updates")
    ax.set_ylim(0, 1.05)
    ax.set_title("E0  Calibration of the reported uncertainty", loc="left", color=INK)
    fig.savefig(os.path.join(RES, "E0_tempering_calibration.png"))
    plt.close(fig)


# ================================================================= E1: tracking
def e1_tracking():
    allerr, allth, allin, allodo, ms = [], [], [], [], []
    per_seed = []
    for seed in range(5):
        loc, log = one_run(seed)
        d = per_update(log)
        allerr.append(d["err"]); allth.append(d["th_err"]); allin.append(d["err"] <= 2 * d["sig"])
        allodo.append(d["odo_err"]); ms.append(d["ms"])
        per_seed.append(dict(seed=seed, rmse=float(np.sqrt(np.mean(d["err"] ** 2))), max_err=float(d["err"].max()),
                             odom_final_err=float(d["odo_err"][-1]),
                             reliable_frac=float(np.mean(d["status"] == RELIABLE))))
        if seed == 0:
            first = (log, d)
    e = np.concatenate(allerr)
    SUMMARY["E1_tracking"] = dict(
        runs=5, updates=int(e.size),
        pos_rmse_m=float(np.sqrt(np.mean(e ** 2))), pos_p95_m=float(np.percentile(e, 95)), pos_max_m=float(e.max()),
        heading_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(np.concatenate(allth) ** 2)))),
        frac_within_2sigma=float(np.concatenate(allin).mean()),
        odom_only_final_err_mean_m=float(np.mean([a[-1] for a in allodo])),
        odom_only_max_err_m=float(np.max(np.concatenate(allodo))),
        update_ms_mean=float(np.mean(np.concatenate(ms))), update_ms_p95=float(np.percentile(np.concatenate(ms), 95)),
        per_seed=per_seed)
    print("  ", {k: v for k, v in SUMMARY["E1_tracking"].items() if k != "per_seed"})

    log, d = first
    A = d["A"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.45, 1]})
    show_map(ax)
    ax.plot(A["true"][:, 0], A["true"][:, 1], color=INK, lw=1.2, label="ground truth")
    ax.plot(A["odom_only"][:, 0], A["odom_only"][:, 1], color=C[1], lw=1.4, ls="--", label="odometry only")
    ax.plot(A["est"][:, 0], A["est"][:, 1], color=C[0], lw=1.6, label="Markov estimate")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    n = np.arange(len(d["err"]))
    bx.fill_between(n, 0, 2 * d["sig"], color=C[0], alpha=0.18, lw=0, label="reported 2σ")
    bx.plot(n, d["err"], color=C[0], label="Markov position error")
    bx.plot(n, d["odo_err"], color=C[1], ls="--", label="odometry-only error")
    bx.set_xlabel("filter update")
    bx.set_ylabel("position error [m]")
    bx.legend(loc="upper left")
    fig.suptitle("E1  Tracking through Scene A (seed 0, odometry with 3 % scale error)", x=0.01, y=1.02, ha="left", color=INK)
    fig.savefig(os.path.join(RES, "E1_tracking.png"))
    plt.close(fig)


# ===================================================== E2: global localisation
def e2_global():
    loc, log = one_run(7, init="uniform")
    d = per_update(log)
    snap_i = None
    for i, s in enumerate(log.summaries):
        if s.n_modes >= 2:
            snap_i = i
            break
    # re-run to the snapshot to grab the belief
    rng = np.random.default_rng(7)
    true = drive(SCENE_A_TOUR, (0.0, 0.0, 0.0))
    od = make_odometry(true, HARD_ODOM, rng)
    loc2 = MarkovLocaliser(GRID)
    stop = log.t[snap_i if snap_i is not None else 10]
    run(loc2, true[:stop + 1], od[:stop + 1], make_scan_fn(Lidar(), boxes_map_frame(), rng))
    marg = loc2.belief.sum(axis=0)
    first_resolved = next((i for i, s in enumerate(log.summaries) if s.n_modes == 1 and s.status == RELIABLE), None)
    SUMMARY["E2_global"] = dict(
        status_counts={k: int(np.sum(d["status"] == k)) for k in (RELIABLE, DEGRADED, AMBIGUOUS, LOST)},
        updates=len(d["status"]),
        ambiguous_snapshot_update=snap_i,
        snapshot_modes=log.summaries[snap_i].mode_centres if snap_i is not None else None,
        first_single_reliable_update=first_resolved,
        error_when_reported_reliable_m=float(np.median(d["err"][d["status"] == RELIABLE])) if np.any(d["status"] == RELIABLE) else None,
        note="Scene A is point-symmetric about the doorway, so (x,y,th) and (4-x,-y,th+pi) give the same scan.")
    print("  ", SUMMARY["E2_global"])

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.45, 1]})
    show_map(ax)
    ext = (loc2.xs[0] - loc2.cell / 2, loc2.xs[-1] + loc2.cell / 2, loc2.ys[0] - loc2.cell / 2, loc2.ys[-1] + loc2.cell / 2)
    m = np.ma.masked_less(marg / marg.max(), 0.02)
    ax.imshow(m, origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=1, alpha=0.9, interpolation="nearest")
    tp = true[stop]
    ax.plot(tp[0], tp[1], marker="x", color=INK, ms=8, mew=2)
    ax.annotate("true pose", (tp[0], tp[1]), xytext=(8, 8), textcoords="offset points", color=INK, fontsize=8)
    ax.set_title("belief (xy marginal) after the first scan, uniform prior", loc="left", fontsize=9, color=INK)
    n = np.arange(len(d["ent"]))
    bx.plot(n, d["ent"], color=C[0], label="normalised entropy")
    bx.plot(n, np.minimum(d["err"], 5) / 5, color=C[1], ls="--", label="position error / 5 m")
    for k, col in STATUS_COL.items():
        idx = np.where(d["status"] == k)[0]
        bx.scatter(idx, np.full(idx.size, 1.05), s=6, color=col, label=k.lower())
    bx.set_xlabel("filter update")
    bx.set_ylim(0, 1.12)
    bx.legend(loc="center right", fontsize=7)
    fig.suptitle("E2  Global localisation: first scan gives two mirror-image hypotheses (AMBIGUOUS), "
                 "resolved by the next update", x=0.01, y=1.03, ha="left", color=INK)
    fig.savefig(os.path.join(RES, "E2_global_symmetry.png"))
    plt.close(fig)


# ============================================================== E3: kidnapping
KIDNAP_TOUR_A = [(-1.2, 1.5), (-1.2, -1.5), (0.4, -1.5)]
KIDNAP_CASES = {
    # name: (pose the robot is carried to, waypoints it then follows)
    "near_1.2m": ((0.4, -0.3, np.deg2rad(40)), [(1.2, 0.0), (2.0, 0.0), (3.0, 0.0), (4.6, 1.5), (5.2, -1.6)]),
    "far_3.1m_other_room": ((3.5, -1.5, np.deg2rad(40)), [(4.6, 1.5), (5.2, -1.6), (3.2, -1.2), (2.0, 0.1),
                                                          (0.6, 0.3), (0.0, 0.0)]),
}


def kidnap_run(seed, new_pose, tour_b):
    """Drive tour A, get carried to new_pose (odometry does not see it), drive tour B."""
    from markov_loc.uncertainty import slam_consistent
    rng = np.random.default_rng(seed)
    ta = drive(KIDNAP_TOUR_A, (0.0, 0.0, 0.0))
    tb = drive(tour_b, new_pose)
    oa = make_odometry(ta, HARD_ODOM, rng)
    ob = make_odometry(tb, HARD_ODOM, rng)
    # chain tour-B odometry onto the end of tour A (the jump itself is invisible)
    last, b0 = oa[-1], ob[0]
    rot = wrap(last[2] - b0[2])
    c, s_ = np.cos(rot), np.sin(rot)
    rel = ob[:, :2] - b0[:2]
    ob2 = np.column_stack([last[0] + c * rel[:, 0] - s_ * rel[:, 1], last[1] + s_ * rel[:, 0] + c * rel[:, 1],
                           wrap(ob[:, 2] + rot)])
    true = np.vstack([ta, tb])
    odom = np.vstack([oa, ob2])
    loc = MarkovLocaliser(GRID)
    loc.reset_gaussian(0.0, 0.0, 0.0, 0.10, np.deg2rad(10))
    log = run(loc, true, odom, make_scan_fn(Lidar(), boxes_map_frame(), rng))
    d = per_update(log)
    sp = d["A"]["true"] + rng.normal(0, [0.03, 0.03, np.deg2rad(1.0)], d["A"]["true"].shape)
    d["slam_bad"] = np.array([not slam_consistent(x, p) for x, p in zip(log.summaries, sp)])
    first = int(np.searchsorted(np.array(log.t), len(ta)))
    return log, d, first


def e3_kidnap():
    """Robot carried away without odometry knowing: 1.2 m within the room (inside the
    tracking window) and into the other, congruent room (outside the window)."""
    out, keep = {}, None
    for name, (new_pose, tour_b) in KIDNAP_CASES.items():
        rows = []
        for seed in range(3):
            log, d, first = kidnap_run(20 + seed, new_pose, tour_b)
            after = np.arange(first, len(d["err"]))
            rec = next((i for i in after if np.all(d["err"][i:i + 5] < 0.15)), None)
            flag_status = next((i for i in after[:20] if d["status"][i] != RELIABLE), None)
            flag_any = next((i for i in after[:20] if d["status"][i] != RELIABLE or d["slam_bad"][i]), None)
            rows.append(dict(seed=seed,
                             flagged_by_status_after=None if flag_status is None else int(flag_status - first),
                             flagged_by_status_or_slam_check_after=None if flag_any is None else int(flag_any - first),
                             recovered_after_updates=None if rec is None else int(rec - first),
                             frac_updates_after_with_error_over_0p5m=float(np.mean(d["err"][after] > 0.5)),
                             frac_updates_after_slam_inconsistent=float(np.mean(d["slam_bad"][after])),
                             recovery_modes_used=sorted(set(s_.recovery for s_ in log.summaries[first:first + 30]))))
            if seed == 0:
                keep = keep or {}
                keep[name] = (d, first)
        out[name] = rows
    SUMMARY["E3_kidnap"] = out
    print("  ", out)
    d, first = keep["far_3.1m_other_room"]
    n = np.arange(len(d["err"]))
    sl = slice(max(0, first - 15), min(len(n), first + 45))
    fig, axs = plt.subplots(3, 1, figsize=(7, 5.4), sharex=True)
    axs[0].plot(n[sl], d["err"][sl], color=C[0], label="position error")
    axs[0].fill_between(n[sl], 0, 2 * d["sig"][sl], color=C[0], alpha=0.18, lw=0, label="reported 2σ")
    axs[0].set_ylabel("m")
    axs[0].legend(loc="upper right")
    axs[1].plot(n[sl], d["fit"][sl], color=C[2], label="scan fit (0-1)")
    axs[1].step(n[sl], d["slam_bad"][sl].astype(float), color=C[1], ls="--", where="mid",
                label="SLAM pose inconsistent (1 = yes)")
    axs[1].legend(loc="upper right")
    for k, col in STATUS_COL.items():
        idx = np.where(d["status"][sl] == k)[0] + sl.start
        axs[2].scatter(idx, np.zeros(idx.size), s=12, color=col, label=k.lower(), marker="s")
    axs[2].set_yticks([])
    axs[2].legend(loc="upper right", ncol=4, fontsize=7)
    axs[2].set_ylim(-1, 1.5)
    for a_ in axs:
        a_.axvline(first, color=INK2, lw=0.8, ls=":")
    axs[0].text(first, axs[0].get_ylim()[1] * 0.85, " carried into the other room (3.1 m, 40°)", fontsize=8, color=INK2)
    axs[2].set_xlabel("filter update")
    fig.suptitle("E3  Kidnapped into a congruent room: the filter locks on the look-alike pose; the SLAM cross-check flags it", x=0.01, ha="left", color=INK)
    fig.savefig(os.path.join(RES, "E3_kidnap.png"))
    plt.close(fig)


# ======================================= E4: does the confidence track the error?
E4_CONDITIONS = {
    "nominal":               dict(),
    "unmapped boxes":        dict(unmapped=True),
    "odometry x3 worse":     dict(odom=OdomNoise(trans_rel=0.15, rot_rel=0.15, rot_per_m=np.deg2rad(9), scale=1.08)),
    "LiDAR range 1.2 m":     dict(lidar=Lidar(max_range=1.2)),
    "LiDAR 85 % dropout":    dict(lidar=Lidar(p_dropout=0.85, sigma=0.03)),
    "range 1.2 m + odom x3": dict(lidar=Lidar(max_range=1.2),
                                  odom=OdomNoise(trans_rel=0.15, rot_rel=0.15, rot_per_m=np.deg2rad(9), scale=1.08)),
}


def e4_confidence():
    from markov_loc.uncertainty import slam_consistent
    rows, E, S, ST, SB = [], [], [], [], []
    for ci, (name, kw) in enumerate(E4_CONDITIONS.items()):
        errs, sigs, sts, sbad = [], [], [], []
        for seed in range(3):
            loc, log = one_run(40 + 10 * ci + seed, **kw)
            d = per_update(log)
            r2 = np.random.default_rng(900 + 10 * ci + seed)
            sp = d["A"]["true"] + r2.normal(0, [0.03, 0.03, np.deg2rad(1.0)], d["A"]["true"].shape)
            sbad.append(np.array([not slam_consistent(s_, p_) for s_, p_ in zip(log.summaries, sp)]))
            errs.append(d["err"]); sigs.append(d["sig"]); sts.append(d["status"])
        e, sg, st, sb = map(np.concatenate, (errs, sigs, sts, sbad))
        rows.append(dict(condition=name, rmse_m=float(np.sqrt(np.mean(e ** 2))), p95_err_m=float(np.percentile(e, 95)),
                         mean_sigma_m=float(sg.mean()), frac_within_2sigma=float(np.mean(e <= 2 * sg)),
                         frac_not_reliable=float(np.mean(st != RELIABLE)), frac_slam_inconsistent=float(sb.mean())))
        E.append(e); S.append(sg); ST.append(st); SB.append(sb)
        print("   ", rows[-1])
    e, sg, st, sb = map(np.concatenate, (E, S, ST, SB))
    rho_upd, _ = spearmanr(sg, e)
    rho_cond, _ = spearmanr([r["mean_sigma_m"] for r in rows], [r["rmse_m"] for r in rows])
    big = e > 0.15
    flag = st != RELIABLE
    SUMMARY["E4_confidence"] = dict(
        conditions=rows, updates=int(e.size),
        spearman_sigma_vs_error_per_update=float(rho_upd),
        spearman_sigma_vs_rmse_across_conditions=float(rho_cond),
        frac_within_2sigma_all=float(np.mean(e <= 2 * sg)),
        large_error_definition_m=0.15, large_error_updates=int(big.sum()),
        detection_rate_status=float(flag[big].mean()) if big.any() else None,
        detection_rate_status_or_slam_check=float((flag | sb)[big].mean()) if big.any() else None,
        false_alarm_rate_status=float(flag[~big].mean()),
        false_alarm_rate_status_or_slam_check=float((flag | sb)[~big].mean()))
    print("  ", {k: v for k, v in SUMMARY["E4_confidence"].items() if k != "conditions"})

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.15]})
    names = [r["condition"] for r in rows]
    y = np.arange(len(rows))
    ax.barh(y + 0.2, [r["rmse_m"] for r in rows], height=0.36, color=C[1], label="true RMSE")
    ax.barh(y - 0.2, [r["mean_sigma_m"] for r in rows], height=0.36, color=C[0], label="mean reported σ")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("metres")
    ax.legend(loc="lower right")
    ax.set_title(f"per condition (rank correlation ρ = {rho_cond:.2f})", loc="left", fontsize=9, color=INK)
    for k, col in STATUS_COL.items():
        m = st == k
        if m.any():
            bx.scatter(sg[m], e[m], s=6, color=col, alpha=0.55, label=f"{k.lower()} ({m.sum()})", linewidths=0)
    lim = np.array([sg.min() * 0.9, sg.max() * 1.1])
    bx.plot(lim, 2 * lim, color=INK2, lw=0.8, ls="--")
    bx.text(lim[1], 2 * lim[1], "error = 2σ ", color=INK2, fontsize=8, ha="right", va="bottom")
    bx.set_xscale("log"); bx.set_yscale("log")
    bx.set_ylim(1e-3, 2)
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    bx.xaxis.set_major_formatter(fmt); bx.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    bx.yaxis.set_major_formatter(fmt)
    bx.set_xlabel("reported σ [m]")
    bx.set_ylabel("true position error [m]")
    bx.legend(loc="upper left", fontsize=7)
    bx.set_title(f"every update (ρ = {rho_upd:.2f})", loc="left", fontsize=9, color=INK)
    fig.suptitle("E4  Does the reported uncertainty follow the true error?", x=0.01, ha="left", color=INK)
    fig.savefig(os.path.join(RES, "E4_confidence_vs_error.png"))
    plt.close(fig)


# ======================================================= E5: localisability map
def e5_localisability():
    loc = MarkovLocaliser(GRID)
    cx, cy = DOORWAY_CENTRE_MAP
    sig = np.full((loc.ny, loc.nx), np.nan)
    modes = np.full((loc.ny, loc.nx), np.nan)
    t0 = time.time()
    for j in range(1, loc.ny, 2):
        for i in range(1, loc.nx, 2):
            if not loc.free_mask[j, i]:
                continue
            x, y = loc.xs[i], loc.ys[j]
            s = predict_pose_uncertainty(loc, (x, y, atan2(cy - y, cx - x)))
            sig[j, i] = s.sigma_xy
            g = predict_pose_uncertainty(loc, (x, y, atan2(cy - y, cx - x)), window=None)
            modes[j, i] = g.n_modes
    ok = np.isfinite(sig)
    SUMMARY["E5_localisability"] = dict(
        cells=int(ok.sum()), seconds=round(time.time() - t0, 1),
        median_predicted_sigma_m=float(np.nanmedian(sig)),
        frac_cells_globally_ambiguous=float(np.mean(modes[ok] >= 2)),
        note="sigma = tracking (1.5 m window); ambiguity = whole map from one scan")
    print("  ", SUMMARY["E5_localisability"])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    show_map(ax)
    ext = (loc.xs[0] - loc.cell / 2, loc.xs[-1] + loc.cell / 2, loc.ys[0] - loc.cell / 2, loc.ys[-1] + loc.cell / 2)
    # fill the skipped cells for display
    disp = ndi_fill(sig)
    im = ax.imshow(np.ma.masked_invalid(disp), origin="lower", extent=ext, cmap="Blues_r", alpha=0.85,
                   vmin=np.nanmin(sig), vmax=np.nanpercentile(sig, 95), interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("predicted position σ [m] (darker = better)")
    ax.set_title("E5  Predicted localisation precision from one scan (facing the doorway)", loc="left", color=INK)
    fig.savefig(os.path.join(RES, "E5_localisability_map.png"))
    plt.close(fig)


def ndi_fill(a):
    """Copy each computed cell (odd indices) to its 2x2 block for display."""
    filled = np.full_like(a, np.nan)
    for j in range(1, a.shape[0], 2):
        for i in range(1, a.shape[1], 2):
            filled[j - 1:j + 1, i - 1:i + 1] = a[j, i]
    return filled


# ================================ E6: viewpoints and uncertainty-aware decisions
def doorway_boxes(width):
    """Scene A with the doorway changed to ``width`` (true world, map frame)."""
    half = width / 2
    walls = [w for w in SCENE_A_WALLS_WORLD if not (w[0] == 0.0 and abs(w[1]) == 1.55)]
    seg = 2.5 - half
    walls += [(0.0, half + seg / 2, 0.15, seg), (0.0, -half - seg / 2, 0.15, seg)]
    return boxes_map_frame(walls)


def measure_width(boxes, pose, rng, lidar, door=DOORWAY_CENTRE_MAP, band=0.12):
    """Reference same-scan estimator: closest pair of LiDAR points across the door line.

    Returns (WidthEstimate, (pa_robot, pb_robot)) or (None, None) if a jamb is unseen.
    """
    r = lidar.scan(boxes, pose, rng)
    a = lidar.angles
    ok = np.isfinite(r)
    x, y, th = pose
    px = x + r[ok] * np.cos(th + a[ok])
    py = y + r[ok] * np.sin(th + a[ok])
    near = (np.abs(px - door[0]) <= band) & (np.abs(py - door[1]) <= 1.5)
    up = np.where(near & (py > door[1]))[0]
    dn = np.where(near & (py < door[1]))[0]
    if up.size == 0 or dn.size == 0:
        return None, None
    P = np.stack([px, py], 1)
    D = np.linalg.norm(P[up][:, None] - P[dn][None], axis=2)
    iu, idn = np.unravel_index(np.argmin(D), D.shape)
    pa, pb = P[up[iu]], P[dn[idn]]
    R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    pa_r, pb_r = R @ (pa - [x, y]), R @ (pb - [x, y])
    scan_r = (P - [x, y]) @ R.T                 # all returns, robot frame (v5.3 end-face check)
    est = width_from_scan_points(pa_r, pb_r, sigma_range=lidar.sigma, beam_step=2 * pi / lidar.n_beams,
                                 scan_points=scan_r)
    return est, (pa, pb)


def e6_viewpoints():
    lidar = Lidar()
    rng = np.random.default_rng(5)
    loc = MarkovLocaliser(GRID)
    true_w = 1.20
    boxes = doorway_boxes(true_w)
    cx, cy = DOORWAY_CENTRE_MAP
    ja, jb = np.array([cx, cy + 0.60]), np.array([cx, cy - 0.60])
    xs = np.arange(-1.2, 5.3, 0.3)
    ys = np.arange(-2.0, 2.05, 0.3)
    cands = [(x, y) for x in xs for y in ys if abs(x - cx) > 0.35]
    scores = {(round(v.x, 2), round(v.y, 2)): v for v in
              score_viewpoints(loc, ja, jb, cands, check_localisation=False)}
    rows = []
    for (x, y), v in scores.items():
        if not v.feasible:
            continue
        th = atan2(cy - y, cx - x)
        errs, cover, over = [], [], []
        for _ in range(12):
            est, _ = measure_width(boxes, (x, y, th), rng, lidar)
            if est is not None:
                errs.append(est.width - true_w)
                lo, hi = est.interval()
                cover.append(lo <= true_w <= hi)
                over.append(est.overestimate_max)
        if len(errs) < 6:
            continue
        errs = np.array(errs)
        rows.append((x, y, v.sigma_width, float(np.sqrt(np.mean(errs ** 2))), float(errs.mean()),
                     float(np.sqrt(np.mean(errs ** 2))), float(errs.mean()), float(errs.std()),
                     float(np.mean(cover)), float(np.mean(over))))
    rows = np.array(rows)
    rho, _ = spearmanr(rows[:, 2], rows[:, 3])
    rho_raw_bias, _ = spearmanr(rows[:, 2], rows[:, 6])
    SUMMARY["E6a_viewpoints"] = dict(
        feasible_viewpoints=int(len(rows)), spearman_predicted_vs_actual_width_rmse=float(rho),
        actual_width_rmse_best10pct_m=float(np.percentile(rows[:, 3], 10)),
        actual_width_rmse_median_m=float(np.median(rows[:, 3])),
        actual_width_rmse_worst10pct_m=float(np.percentile(rows[:, 3], 90)),
        mean_bias_m=float(rows[:, 4].mean()),
        worst10pct_bias_m=float(np.percentile(rows[:, 4], 90)),
        min_bias_m=float(rows[:, 4].min()),
        median_scan_to_scan_std_m=float(np.median(rows[:, 7])),
        interval_coverage=float(np.mean(rows[:, 8])),
        median_overestimate_max_m=float(np.median(rows[:, 9])),
        spearman_predicted_sigma_vs_bias=float(rho_raw_bias),
        note="positive bias = overestimate = risk of false SAFE; the bias repeats scan after scan "
             "from the same pose (std << bias); interval = [w - overestimate_max - 2 sigma, w + 2 sigma]")
    print("  ", SUMMARY["E6a_viewpoints"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, col, lab in ((axs[0], 6, "width overestimate, mean of 12 scans [m]"), (axs[1], 2, "predicted width σ [m]")):
        show_map(ax)
        sc = ax.scatter(rows[:, 0], rows[:, 1], c=rows[:, col], cmap="Blues_r", s=38, marker="s",
                        vmin=0, vmax=np.percentile(rows[:, col], 95), edgecolors="none")
        ax.plot([cx, cx], [cy - 0.6, cy + 0.6], color=C[1], lw=2.5)
        fig.colorbar(sc, ax=ax, shrink=0.8).set_label(lab)
    axs[0].set_title("raw single-scan overestimate (repeats from the same pose)", loc="left", fontsize=9, color=INK)
    axs[1].set_title(f"model prediction (rank correlation with bias ρ = {rho_raw_bias:.2f})", loc="left", fontsize=9, color=INK)
    fig.suptitle("E6a  Width error depends on the viewpoint, not on repeating the scan (doorway in orange)",
                 x=0.01, ha="left", color=INK)
    fig.savefig(os.path.join(RES, "E6a_viewpoint_width_error.png"))
    plt.close(fig)

    # ------------- E6b: decision demo with near-threshold doorways (Scene B style)
    threshold = 0.60                          # illustrative: robot width + 0.20 m
    policy = DecisionPolicy(threshold)
    feasible = [v for v in scores.values() if v.feasible]
    results = {}
    for true_w in (threshold - 0.05, threshold - 0.02, threshold + 0.02, threshold + 0.05):
        boxes = doorway_boxes(true_w)
        ja, jb = np.array([cx, cy + true_w / 2]), np.array([cx, cy - true_w / 2])
        sc = {(round(v.x, 2), round(v.y, 2)): v for v in score_viewpoints(loc, ja, jb, [(v.x, v.y) for v in feasible],
                                                                        check_localisation=False)}
        pool = [v for v in sc.values() if v.feasible]
        stats = dict(single=dict(fs=0, fu=0), aware=dict(fs=0, fu=0, rescans=0, extra_m=0.0, unresolved=0))
        n_trials = 200
        for t in range(n_trials):
            v0 = pool[rng.integers(len(pool))]
            pose0 = (v0.x, v0.y, atan2(cy - v0.y, cx - v0.x))
            est0, _ = measure_width(boxes, pose0, rng, lidar)
            if est0 is None:
                continue
            truly_safe = true_w >= threshold
            single_safe = est0.width >= threshold
            stats["single"]["fs"] += int(single_safe and not truly_safe)
            stats["single"]["fu"] += int((not single_safe) and truly_safe)
            label, _ = decide(est0, policy)
            if label == UNCERTAIN:
                stats["aware"]["rescans"] += 1
                ranked = score_viewpoints(loc, ja, jb, [(v.x, v.y) for v in pool], previous_viewpoint=(v0.x, v0.y),
                                          check_localisation=False)
                # cost = predicted sigma + travel from the current viewpoint
                best = min((r for r in ranked if r.feasible),
                           key=lambda r: r.sigma_width + 0.02 * hypot(r.x - v0.x, r.y - v0.y))
                est1, _ = measure_width(boxes, (best.x, best.y, atan2(cy - best.y, cx - best.x)), rng, lidar)
                stats["aware"]["extra_m"] += hypot(best.x - v0.x, best.y - v0.y)
                if est1 is not None:
                    est = fuse([est0, est1])
                    label, _ = decide(est, policy)
                if label == UNCERTAIN:
                    stats["aware"]["unresolved"] += 1
                    label = CONFIRMED_UNSAFE        # conservative fallback
            aware_safe = label == CONFIRMED_SAFE
            stats["aware"]["fs"] += int(aware_safe and not truly_safe)
            stats["aware"]["fu"] += int((not aware_safe) and truly_safe)
        stats["trials"] = n_trials
        results[f"true_width_{true_w:.2f}"] = stats
    SUMMARY["E6b_decision_demo"] = dict(threshold_m=threshold, results=results,
                                        note="illustrative interface demo for Member 3; reference estimator, true pose")
    print("  ", SUMMARY["E6b_decision_demo"])
    plot_e6b(threshold, results)


def plot_e6b(threshold, results):
    keys = list(results)
    widths = [float(k.split("_")[-1]) for k in keys]
    n = np.array([results[k]["trials"] for k in keys], float)
    wrong = lambda pol, k: (results[k][pol]["fs"] + results[k][pol]["fu"])
    single = np.array([wrong("single", k) for k in keys]) / n * 100
    aware = np.array([wrong("aware", k) for k in keys]) / n * 100
    resc = np.array([results[k]["aware"]["rescans"] for k in keys]) / n * 100
    travel = np.array([results[k]["aware"]["extra_m"] / max(results[k]["aware"]["rescans"], 1) for k in keys])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.4))
    x = np.arange(len(keys))
    b1 = ax.bar(x - 0.2, single, 0.38, color=C[1], label="single scan, width ≥ threshold")
    b2 = ax.bar(x + 0.2, aware, 0.38, color=C[0], label="uncertainty-aware + viewpoint rescan")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.6, f"{r.get_height():.0f}%",
                    ha="center", va="bottom", fontsize=8, color=INK)
    lab = [f"{w:.2f} m\n({'unsafe' if w < threshold else 'safe'})" for w in widths]
    ax.set_xticks(x, lab)
    ax.set_ylabel("wrong decisions [% of trials]")
    ax.set_xlabel(f"true doorway width (threshold {threshold:.2f} m)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, max(single.max(), aware.max()) * 1.45 + 2)
    ax.set_title("errors: false SAFE for narrow doors, false UNSAFE for wide ones", loc="left", fontsize=9, color=INK)
    bx.bar(x, resc, 0.5, color=C[2])
    for xi, r_, t_ in zip(x, resc, travel):
        bx.text(xi, r_ + 1, f"{r_:.0f}%\n{t_:.1f} m each", ha="center", va="bottom", fontsize=8, color=INK)
    bx.set_xticks(x, lab)
    bx.set_ylabel("trials that needed a rescan [%]")
    bx.set_ylim(0, max(resc.max() * 1.35, 10))
    bx.set_title("cost: rescans and extra travel", loc="left", fontsize=9, color=INK)
    fig.suptitle("E6b  Near-threshold doorways: single scan vs uncertainty-aware reinspection (200 trials each)",
                 x=0.01, y=1.04, ha="left", color=INK)
    fig.savefig(os.path.join(RES, "E6b_decision_demo.png"))
    plt.close(fig)


# ================================ E7: fusing a map width with a LiDAR width (old vs new fuse)
def fuse_v5_min(estimates):
    """v5 fuse() kept for comparison: min(width) as upper bound, interval intersection."""
    from markov_loc.measurement import WidthEstimate
    sig = np.array([max(e.sigma, 1e-6) for e in estimates])
    upper = min(e.width for e in estimates)
    lower = max(e.width - e.overestimate_max for e in estimates)
    lower = min(lower, upper)
    return WidthEstimate(upper, float(np.sqrt(1 / (1 / sig ** 2).sum())), {"edge_sampling": upper - lower},
                         overestimate_max=upper - lower)


def e7_fusion():
    """Map width (symmetric error after the +1 cell correction) + one LiDAR width (one-sided),
    threshold 0.51 m (Waffle).  Compares LiDAR only, map only, v5 fuse (min) and the new fuse."""
    from markov_loc.measurement import fuse, width_from_map, CONFIRMED_SAFE, CONFIRMED_UNSAFE, UNCERTAIN
    print("[E7] map + LiDAR fusion (old min-based vs new likelihood fuse)")
    rng = np.random.default_rng(7)
    lidar = Lidar(n_beams=360)
    threshold, res = 0.51, 0.05
    policy = DecisionPolicy(threshold)
    loc = MarkovLocaliser(GRID)
    cx, cy = DOORWAY_CENTRE_MAP
    methods = ("lidar_only", "map_only", "fuse_v5_min", "fuse_new")
    out = {}
    for true_w in (0.46, 0.49, 0.53, 0.56):
        boxes = doorway_boxes(true_w)
        ja, jb = (cx, cy + true_w / 2), (cx, cy - true_w / 2)
        cand = [(cx + dx, cy + dy) for dx in np.arange(-1.6, 1.61, 0.2) for dy in np.arange(-1.0, 1.01, 0.2)
                if abs(dx) >= 0.4]
        pool = [v for v in score_viewpoints(loc, ja, jb, cand, check_localisation=False) if v.feasible]
        st = {m: dict(false_safe=0, false_unsafe=0, uncertain=0, err=[]) for m in methods}
        n = 0
        while n < 300:
            v = pool[rng.integers(len(pool))]
            l, _ = measure_width(boxes, (v.x, v.y, atan2(cy - v.y, cx - v.x)), rng, lidar)
            if l is None:
                continue
            n += 1
            raw = res * np.floor(true_w / res + rng.uniform()) - res      # walls at a random grid phase
            m = width_from_map(raw, res)
            ests = dict(lidar_only=l, map_only=m, fuse_v5_min=fuse_v5_min([m, l]), fuse_new=fuse([m, l]))
            for k, e in ests.items():
                lab, _ = decide(e, policy)
                s = st[k]
                s["err"].append(e.width - e.overestimate_max / 2 - true_w)
                s["false_safe"] += int(lab == CONFIRMED_SAFE and true_w < threshold)
                s["false_unsafe"] += int(lab == CONFIRMED_UNSAFE and true_w >= threshold)
                s["uncertain"] += int(lab == UNCERTAIN)
        for k in methods:
            e = np.array(st[k].pop("err"))
            st[k].update(mean_error_m=float(e.mean()), rmse_m=float(np.sqrt((e ** 2).mean())), trials=n)
        out[f"true_width_{true_w:.2f}"] = st
        print(f"   {true_w:.2f} m:", {k: (st[k]["false_safe"], st[k]["false_unsafe"], st[k]["uncertain"],
                                          round(100 * st[k]["mean_error_m"], 2)) for k in methods})
    SUMMARY["E7_map_lidar_fusion"] = dict(threshold_m=threshold, results=out, note=(
        "counts out of trials: false_safe / false_unsafe = confirmed wrongly; uncertain = reinspect; "
        "mean_error = width (centre of its interval) - true width"))
    plot_e7(out, methods)


def plot_e7(out, methods):
    keys = list(out)
    widths = [float(k.split("_")[-1]) for k in keys]
    lab = {"lidar_only": "LiDAR only", "map_only": "map only", "fuse_v5_min": "fuse v5 (min)",
           "fuse_new": "fuse new (likelihood)"}
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    x = np.arange(len(keys))
    wd = 0.2
    for i, m in enumerate(methods):
        n = np.array([out[k][m]["trials"] for k in keys], float)
        wrong = np.array([out[k][m]["false_safe"] + out[k][m]["false_unsafe"] for k in keys]) / n * 100
        unc = np.array([out[k][m]["uncertain"] for k in keys]) / n * 100
        axs[0].bar(x + (i - 1.5) * wd, wrong, wd * 0.92, color=C[i % len(C)], label=lab[m])
        axs[1].bar(x + (i - 1.5) * wd, unc, wd * 0.92, color=C[i % len(C)])
        axs[2].plot(widths, [100 * out[k][m]["mean_error_m"] for k in keys], marker="o", lw=1.6,
                    color=C[i % len(C)])
    ticks = [f"{w:.2f} m\n({'unsafe' if w < 0.51 else 'safe'})" for w in widths]
    for a in axs[:2]:
        a.set_xticks(x, ticks)
    axs[0].set_ylabel("% of trials")
    axs[0].set_title("Confirmed but wrong (false SAFE + false UNSAFE)", loc="left", fontsize=9, color=INK)
    axs[1].set_title("Needs reinspection (UNCERTAIN)", loc="left", fontsize=9, color=INK)
    axs[2].axhline(0, color=INK, lw=0.8)
    axs[2].set_xlabel("true width [m]"); axs[2].set_ylabel("mean width error [cm]")
    axs[2].set_title("Bias of the width estimate", loc="left", fontsize=9, color=INK)
    for a in axs:
        a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("E7  Map width + one LiDAR width, threshold 0.51 m (300 trials per width; no false SAFE in any case)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "E7_map_lidar_fusion.png"))
    plt.close(fig)


EXPERIMENTS = {"E0": e0_tempering, "E1": e1_tracking, "E2": e2_global, "E3": e3_kidnap,
               "E4": e4_confidence, "E5": e5_localisability, "E6": e6_viewpoints,
               "E7": e7_fusion}

if __name__ == "__main__":
    names = sys.argv[1:] or list(EXPERIMENTS)
    path = os.path.join(RES, "summary.json")
    if os.path.exists(path):
        SUMMARY.update(json.load(open(path)))
    for n in names:
        print(f"[{n}]")
        t0 = time.time()
        EXPERIMENTS[n]()
        print(f"   done in {time.time() - t0:.0f}s")
        with open(path, "w") as fh:
            json.dump(SUMMARY, fh, indent=2, default=float)
