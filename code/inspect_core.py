"""Group 24 full-system test: passage detection + live LiDAR inspection logic (no ROS imports).

Who does what (all three members' work is used as delivered, plus the fixes noted):
  Member 1 (Yi)   world files, spawn poses, Nav2 parameters, exploration goals, the checkpoint
                  idea (/markov_loc/observe_now, fresh status, scan-time TF, median of 3 scans,
                  no sigma reduction for repeated scans at one pose), the 0.30 m view-separation
                  guard and the YAML-aware map decoding fix for Member 3's detector.
  Member 2        Markov localiser v5.3 (status, sigma, SLAM check, observe_now), width model,
                  fusion and decision rule (markov_loc.measurement).
  Member 3 (Yara) passage detection on the saved SLAM map (wall openings + restricted
                  clearances), map-based first assessment, passage boundaries, the
                  map+LiDAR reassessment flow and the 3-attempt reinspection limit.

Changes made here for the test (reported to the team):
  * candidates seen only once (count == 1) are KEPT and inspected (Member 3's count >= 2
    filter dropped B1/C4 on the live maps); they are marked support=1 in the results;
  * jamb points are chosen as in Member 1's live script (points near the wall line inside a
    localisation-dependent band, split at the largest gap near the centre), generalised to any
    wall direction, taking the innermost point on each side; Member 2's v5.3 checks
    (end face seen, returns inside the opening) are applied through scan_points.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M3 = os.path.join(HERE, "member3")
if M3 not in sys.path:
    sys.path.insert(0, M3)

from markov_loc.grid_map import GridMap                                   # noqa: E402
from markov_loc.measurement import (width_from_scan_points, width_from_map, fuse, decide,  # noqa: E402
                                    DecisionPolicy, door_search_band, association_check,
                                    WidthEstimate)

THRESHOLD = 0.51
SPAWN_OFFSET = {"A": (2.0, 0.0), "B": (2.0, 0.0), "C": (4.0, 3.0)}   # map = world + offset (spawn pose)
SPAWN_WORLD = {"A": (-2.0, 0.0), "B": (-2.0, 0.0), "C": (-4.0, -3.0)}


# ------------------------------------------------------------------ map snapshot
def write_map_folder(folder, width, height, res, ox, oy, data):
    """Save an OccupancyGrid (row-major, origin bottom-left) as map.pgm + map.yaml (trinary)."""
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    a = np.asarray(data, dtype=np.int16).reshape(height, width)
    img = np.full((height, width), 205, np.uint8)
    img[a == 0] = 254
    img[a >= 65] = 0
    Image.fromarray(img[::-1]).save(os.path.join(folder, "map.pgm"))
    with open(os.path.join(folder, "map.yaml"), "w") as fh:
        fh.write(f"image: map.pgm\nmode: trinary\nresolution: {res}\norigin: [{ox}, {oy}, 0.0]\n"
                 f"negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    return GridMap.from_occupancy_values(np.asarray(data).ravel(), width, height, res, (ox, oy))


# ------------------------------------------------------------------ Member 3: detection
def detect_passages(folder, grid, keep_single_support=True, dedup_m=0.35):
    """Member 3's detector on the saved map. Returns passages with geometry in the map frame."""
    from doorway_detector import (load_map, detect_wall_openings, detect_restricted_clearances,
                                  merge_candidates)
    from passage_interface import assess_passage
    from viewpoint_selection import passage_boundaries
    g, res, _ = load_map(folder)
    cands = ([("wall_opening", c) for c in merge_candidates(detect_wall_openings(g, res, min_wall_length=6))]
             + [("restricted_clearance", c) for c in merge_candidates(detect_restricted_clearances(g, res))])
    out = []
    for ptype, c in cands:
        # single-support candidates are kept for wall openings only (B1/C4 were seen once on the live maps);
        # single-support restricted clearances were all spurious in the 27 Nov Scene C run (6 of 6, 4 min wasted)
        min_count = 1 if (keep_single_support and ptype == "wall_opening") else 2
        if c["count"] < min_count:
            continue
        p = {"passage_type": ptype, "orientation": c["orientation"], "row": c["row"], "col": c["col"],
             "count": c["count"]}
        p.update(assess_passage(doorway_id="?", measured_width=c["width_m"], resolution=res,
                                loc_status="RELIABLE", threshold=THRESHOLD))
        ja, jb = passage_boundaries(p, grid)
        centre = (ja + jb) / 2
        if any(np.hypot(*(centre - q["centre"])) < dedup_m for q in out):
            continue
        u = (jb - ja) / max(np.hypot(*(jb - ja)), 1e-9)
        p.update(jamb_a=ja, jamb_b=jb, centre=centre, u=u, n=np.array([-u[1], u[0]]))
        out.append(p)
    # stable IDs: strongest support first, then left-to-right
    out.sort(key=lambda q: (-q["count"], q["centre"][0], q["centre"][1]))
    for i, q in enumerate(out, 1):
        q["doorway_id"] = f"P{i}"
    return out


# ------------------------------------------------------------------ viewpoints
def clearance_map(grid):
    from scipy.ndimage import distance_transform_edt
    blocked = ~grid.free if hasattr(grid, "free") else (grid.occ != 0)
    return distance_transform_edt(~blocked) * grid.resolution


def _free_with_clearance(grid, clr, xy, min_clear):
    try:
        r, c = grid.world_to_cell(*xy)
    except Exception:
        return False
    if not (0 <= r < grid.height and 0 <= c < grid.width):
        return False
    return bool(clr[r, c] >= min_clear)


def viewpoint_candidates(p, grid, clr, robot_xy, standoffs=(1.0, 0.8, 1.2), laterals=(0.0, 0.25, -0.25),
                         side=None, min_clear=0.30):
    """Positions in front of the passage (on the wall normal), facing its centre, sorted by
    distance from the robot. side: +1 / -1 to stay on one side (reinspection)."""
    c, u, n = p["centre"], p["u"], p["n"]
    out = []
    for s in ((side,) if side else (1, -1)):
        for d in standoffs:
            for l in laterals:
                xy = c + s * d * n + l * u
                if _free_with_clearance(grid, clr, xy, min_clear):
                    yaw = math.atan2(*(c - xy)[::-1])
                    out.append({"x": float(xy[0]), "y": float(xy[1]), "yaw": yaw, "side": s,
                                "standoff": d, "lateral": l})
    out.sort(key=lambda v: (v["standoff"] != 1.0, abs(v["lateral"]),
                            math.hypot(v["x"] - robot_xy[0], v["y"] - robot_xy[1])))
    if side is None and out:            # prefer the side the robot is on
        s_robot = 1 if (np.asarray(robot_xy) - c) @ n > 0 else -1
        out.sort(key=lambda v: v["side"] != s_robot)
    return out


def reinspection_viewpoints(p, grid, clr, previous, min_separation=0.30):
    """Same side, different view (Member 1's guard: actual views >= 0.30 m apart)."""
    cands = viewpoint_candidates(p, grid, clr, (previous[0]["x"], previous[0]["y"]),
                                 standoffs=(0.7, 0.6, 1.0, 1.3), laterals=(0.35, -0.35, 0.2, -0.2, 0.0),
                                 side=previous[0]["side"])
    keep = [v for v in cands if all(math.hypot(v["x"] - q["x"], v["y"] - q["y"]) >= min_separation
                                    for q in previous)]
    keep.sort(key=lambda v: (v["standoff"] > 0.8, -abs(v["lateral"])))
    return keep


# ------------------------------------------------------------------ one scan
def scan_points_laser(ranges, angle_min, angle_inc, rmin=0.12, rmax=3.5):
    r = np.asarray(ranges, float)
    a = angle_min + np.arange(len(r)) * angle_inc
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    return np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]


def laser_to_map(pts, T):
    x, y, yaw = T
    c, s = math.cos(yaw), math.sin(yaw)
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def select_jambs(pts_map, p, sigma_xy, reach=0.6):
    """Innermost return on each side of the opening, among returns near the wall line."""
    c, u, n = p["centre"], p["u"], p["n"]
    hw = p["measured_width_m"] / 2
    band = door_search_band(0.075, max(sigma_xy, 0.0))
    if p.get("passage_type") == "restricted_clearance":
        band += 0.30        # the obstacle's near face may stand well in front of the wall line (C1: 0.225 m)
    a = (pts_map - c) @ u
    b = (pts_map - c) @ n
    near = np.where((np.abs(b) <= band) & (np.abs(a) <= hw + 0.05 + reach))[0]
    if near.size < 4:
        raise ValueError("too few returns near the wall line")
    order = near[np.argsort(a[near])]
    av = a[order]
    gaps, mids = np.diff(av), (av[1:] + av[:-1]) / 2
    allowed = (np.abs(mids) <= max(0.25, 0.5 * hw) + 3 * sigma_xy) & (gaps >= 0.10)
    if not allowed.any():
        raise ValueError("no clear opening among the wall returns")
    k = int(np.argmax(np.where(allowed, gaps, -1)))
    left, right = order[: k + 1], order[k + 1:]
    if left.size < 2 or right.size < 2:
        raise ValueError("both jambs need at least two returns")
    return int(order[k]), int(order[k + 1]), {"band_m": float(band), "gap_m": float(gaps[k]),
                                              "near_returns": int(near.size)}


def measure_one_scan(ranges, angle_min, angle_inc, T_map_laser, p, sigma_xy, rmin=0.12, rmax=3.5):
    pts = scan_points_laser(ranges, angle_min, angle_inc, rmin, rmax)
    pm = laser_to_map(pts, T_map_laser)
    i, j, info = select_jambs(pm, p, sigma_xy)
    yaw = T_map_laser[2]
    u_laser = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]]) @ p["u"]
    est = width_from_scan_points(pts[i], pts[j], sigma_range=0.01, beam_step=abs(angle_inc), scan_points=pts,
                                 door_axis=u_laser)
    if p.get("passage_type") != "restricted_clearance":
        # an obstacle-side point is legitimately off the wall line, so this check is for wall openings only
        est.flags = list(est.flags) + list(association_check(pm[i], pm[j], tuple(p["u"])))
    return {"estimate": est, "jamb_laser": [pts[i].tolist(), pts[j].tolist()],
            "jamb_map": [pm[i].tolist(), pm[j].tolist()], "info": info,
            "range_m": float(np.mean([np.hypot(*pts[i]), np.hypot(*pts[j])]))}


def median_of_scans(samples):
    """Member 1's rule: median of the scans at one pose, sigma NOT reduced."""
    ok = [s for s in samples if s.get("estimate") is not None]
    if not ok:
        return None
    ok.sort(key=lambda s: s["estimate"].width)
    est = ok[len(ok) // 2]["estimate"]
    spread = ok[-1]["estimate"].width - ok[0]["estimate"].width
    if spread > 0.05:
        est = WidthEstimate(**{**est_to_dict(est), "flags": list(est.flags) +
                               ["repeated scan widths differ by more than 0.05 m"]})
    return est


# ------------------------------------------------------------------ decisions
def selective_decision(p, view_estimates, loc_status, resolution, k=3.0):
    """Member 3's flow with Member 2's fusion: map width + every LiDAR view, one decision.

    The map width is a coarse prior.  If it contradicts the LiDAR (27 Nov, C4: map 0.775 m after the
    one-cell correction, three LiDAR views 0.685-0.699 m, true 0.70 m), it is not allowed to block the
    decision forever: with one LiDAR view we reinspect; once two or more views agree with each other,
    the decision is made from the LiDAR views alone and the map is reported as ignored."""
    map_est = width_from_map(p["measured_width_m"], resolution)
    good = [e for e in view_estimates if e is not None and not e.flags]
    if not good:
        return "UNCERTAIN", "no LiDAR view passed the checks yet", None
    lidar = fuse(good)
    if lidar.flags:                                   # the LiDAR views disagree with each other
        return "UNCERTAIN", "LiDAR views disagree: " + "; ".join(lidar.flags), lidar
    gap = map_est.width - lidar.width
    tol = k * (map_est.sigma ** 2 + lidar.sigma ** 2) ** 0.5
    map_ok = -tol - lidar.overestimate_max <= gap <= tol
    if map_ok:
        fused = fuse([map_est] + good)
        note = ""
    elif len(good) >= 2:
        fused = lidar
        note = f" [map width {map_est.width:.3f} m ignored: {len(good)} agreeing LiDAR views give {lidar.width:.3f} m]"
    else:
        return "UNCERTAIN", (f"map width {map_est.width:.3f} m and LiDAR {lidar.width:.3f} m disagree; "
                             "second view needed"), lidar
    dec, reason = decide(fused, DecisionPolicy(THRESHOLD), loc_status=loc_status)
    return dec, reason + note, fused


def naive_decision(width):
    """Baseline: one LiDAR width against the threshold, no uncertainty."""
    return "CONFIRMED_SAFE" if width >= THRESHOLD else "CONFIRMED_UNSAFE"


def est_to_dict(e):
    if e is None:
        return None
    from dataclasses import asdict
    d = asdict(e)
    if d.get("end_face_seen") is not None:
        d["end_face_seen"] = list(d["end_face_seen"])
    return d


# ------------------------------------------------------------------ ground truth (evaluation only)
def load_ground_truth(path):
    rows = [l.strip().split(",") for l in open(path) if l.strip()]
    h = rows[0]
    out = []
    for r in rows[1:]:
        d = dict(zip(h, r))
        out.append({"id": d.get("door_id") or d.get("passage_id"), "x": float(d["world_x_m"]),
                    "y": float(d["world_y_m"]), "width": float(d["clear_width_m"]),
                    "cls": d["expected_class"]})
    return out


def match_ground_truth(passages, gt, scene, max_dist=0.7):
    off = np.array(SPAWN_OFFSET[scene])
    used = {}
    for p in passages:
        w = p["centre"] - off
        best = min(gt, key=lambda g: math.hypot(g["x"] - w[0], g["y"] - w[1]))
        d = math.hypot(best["x"] - w[0], best["y"] - w[1])
        p["gt"] = best if d <= max_dist else None
        p["gt_distance_m"] = d
        if p["gt"]:
            used.setdefault(best["id"], []).append(p["doorway_id"])
    missed = [g["id"] for g in gt if g["id"] not in used]
    return used, missed


def correct(decision, cls):
    if decision == "CONFIRMED_SAFE":
        return cls == "safe"
    if decision == "CONFIRMED_UNSAFE":
        return cls == "unsafe"
    return None          # not confirmed: neither right nor wrong (counted as unresolved)


def to_json(obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, WidthEstimate):
            return est_to_dict(o)
        raise TypeError(type(o))
    return json.dumps(obj, indent=1, default=conv, ensure_ascii=False)
