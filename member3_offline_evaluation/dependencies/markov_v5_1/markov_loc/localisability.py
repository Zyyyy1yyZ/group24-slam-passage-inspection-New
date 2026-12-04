"""How well could the robot localise, and measure a passage, from a given pose?

Used to choose a *reinspection viewpoint* (proposal feedback: a second scan from
the same pose repeats the same errors; pick a different, informative, safe pose).

predict_pose_uncertainty(loc, pose)
    Ray-casts the scan the robot would see at ``pose`` in the current map, runs
    one Bayes correction of that scan against a uniform prior over the whole
    map, and summarises the result.  Low sigma + one mode = good place to
    localise; several modes = the place looks like somewhere else (symmetry).

score_viewpoints(loc, jamb_a, jamb_b, candidates, ...)
    For each candidate (x, y): is it far enough from walls, can both jambs be
    seen, what width error is predicted from there (edge sampling + range noise),
    how good is localisation there, and how different is the view from the
    previous measurement.  Lower cost is better.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, hypot, pi

import numpy as np

from .measurement import width_from_scan_points
from .uncertainty import summarise, StatusThresholds


def planning_localiser(loc):
    """Localiser on the same map but with finished-map semantics for unknown space
    (cfg.p_unknown_finished_map); built once and cached on ``loc``."""
    from dataclasses import replace
    from .localiser import MarkovLocaliser
    cfg = loc.cfg
    if cfg.p_unknown_hit == cfg.p_unknown_finished_map:
        return loc
    cached = getattr(loc, "_planning", None)
    if cached is None or cached.grid is not loc.grid:
        cached = MarkovLocaliser(loc.grid, replace(cfg, p_unknown_hit=cfg.p_unknown_finished_map))
        loc._planning = cached
    return cached


def predict_pose_uncertainty(loc, pose, n_beams=360, thresholds: StatusThresholds | None = None,
                             window="tracking"):
    """window: "tracking" (default) = only poses within cfg.tracking_window of ``pose``
    compete, as in the running filter; None = whole map (global relocalisation)."""
    x, y, th = pose
    angles = -pi + np.arange(n_beams) * (2 * pi / n_beams)
    loc = planning_localiser(loc)
    cfg = loc.cfg
    lx = x + cfg.lidar_x * np.cos(th) - cfg.lidar_y * np.sin(th)
    ly = y + cfg.lidar_x * np.sin(th) + cfg.lidar_y * np.cos(th)
    ranges = loc.grid.raycast(lx, ly, th + cfg.lidar_yaw + angles, cfg.max_range)
    ranges = np.where(ranges >= cfg.max_range, np.inf, ranges)
    ll = loc.scan_log_likelihood(ranges, angles) * cfg.likelihood_weight
    ll[:, ~loc.free_mask] = -np.inf
    if window == "tracking" and loc.cfg.tracking_window:
        far = np.hypot(loc.xs[None, :] - x, loc.ys[:, None] - y) > loc.cfg.tracking_window
        ll[:, far] = -np.inf
        if loc.cfg.heading_window:          # same heading gate as the running filter
            dth = np.abs((loc.thetas - th + pi) % (2 * pi) - pi)
            ll[dth > loc.cfg.heading_window] = -np.inf
    post = np.exp(ll - ll.max())
    post /= post.sum()
    return summarise(loc, thresholds, belief=post)


def _visible(loc, x, y, target, tol=0.12):
    ang = atan2(target[1] - y, target[0] - x)
    d = hypot(target[0] - x, target[1] - y)
    r = loc.grid.raycast(x, y, np.array([ang]), d + 0.5)[0]
    return r >= d - tol, d


@dataclass
class ViewpointScore:
    x: float
    y: float
    feasible: bool
    reason: str
    sigma_width: float = np.inf          # predicted width error: sigma + one-sided overestimate [m]
    sigma_pose: float = np.inf
    n_modes: int = 0
    view_change_deg: float = 0.0
    cost: float = np.inf


def score_viewpoints(loc, jamb_a, jamb_b, candidates, previous_viewpoint=None,
                     min_clearance=0.25, min_view_change_deg=30.0, max_range=3.0,
                     beam_step=np.deg2rad(1.0), sigma_range=0.01, w_pose=1.0,
                     check_localisation=True):
    """Rank candidate reinspection viewpoints for the passage between two jamb points (map frame)."""
    jamb_a, jamb_b = np.asarray(jamb_a, float), np.asarray(jamb_b, float)
    centre = (jamb_a + jamb_b) / 2
    out = []
    for (x, y) in candidates:
        row, col = loc.grid.world_to_cell(x, y)
        if not loc.grid.in_bounds(row, col) or not loc.grid.free[row, col]:
            out.append(ViewpointScore(x, y, False, "not free"))
            continue
        if loc.dist[row, col] < min_clearance:
            out.append(ViewpointScore(x, y, False, "too close to obstacles"))
            continue
        vis_a, ra = _visible(loc, x, y, jamb_a)
        vis_b, rb = _visible(loc, x, y, jamb_b)
        if not (vis_a and vis_b):
            out.append(ViewpointScore(x, y, False, "jamb not visible"))
            continue
        if max(ra, rb) > max_range:
            out.append(ViewpointScore(x, y, False, "too far"))
            continue
        change = 0.0
        if previous_viewpoint is not None:
            a1 = atan2(previous_viewpoint[1] - centre[1], previous_viewpoint[0] - centre[0])
            a2 = atan2(y - centre[1], x - centre[0])
            change = abs(np.rad2deg((a2 - a1 + pi) % (2 * pi) - pi))
            if change < min_view_change_deg and hypot(x - previous_viewpoint[0], y - previous_viewpoint[1]) < 0.5:
                out.append(ViewpointScore(x, y, False, "same view as before", view_change_deg=change))
                continue
        # predicted same-scan width error from here (robot-frame points, heading irrelevant):
        # symmetric noise + the one-sided edge-sampling error, which vanishes for a
        # jamb whose end face is visible from this viewpoint
        est = width_from_scan_points(jamb_a - [x, y], jamb_b - [x, y],
                                     sigma_range=sigma_range, beam_step=beam_step)
        sigma_w = est.sigma + est.overestimate_max
        if check_localisation:
            th = atan2(centre[1] - y, centre[0] - x)
            s = predict_pose_uncertainty(loc, (x, y, th))
            sp, nm = s.sigma_xy, s.n_modes
        else:
            sp, nm = 0.0, 1
        cost = sigma_w + w_pose * sp * (1.0 if nm <= 1 else 3.0)
        out.append(ViewpointScore(x, y, True, "ok", sigma_w, sp, nm, change, cost))
    out.sort(key=lambda v: v.cost)
    return out
