"""Uncertainty of passage-width measurements, split by where it comes from.

This is the bridge between localisation (Member 2) and the passage classifier
(Member 3).  It answers the proposal feedback:

* the safety decision must not treat the width as exact -> every estimate gets
  a standard deviation ``sigma_w`` and an *uncertainty budget*;
* reinspection should be triggered by how reliable the estimate is, not only by
  how close it is to the threshold -> ``decide`` uses width AND sigma_w;
* "genuinely too narrow" vs "only looks narrow because of map / localisation /
  sensing" -> ``decide`` returns CONFIRMED_UNSAFE only when even the optimistic
  bound is below the threshold, and names the dominant error source otherwise;
* measurements taken while localisation is AMBIGUOUS or LOST are not trusted.

Error sources modelled (all 1-sigma, metres, along the width direction):
    sensor          LiDAR range noise on the two jamb points
    edge_sampling   the jamb corner lies somewhere between two neighbouring beams;
                    the nearest hit is beyond the corner, so this error is ONE-SIDED
                    (raw width can only be too large, by up to one beam spacing per
                    jamb) -> stored as ``overestimate_max``, not in sigma
    localisation    pose error; cancels for two points from the SAME scan, does
                    not cancel when the jambs come from different scans / poses
    map_quantisation width read from occupancy cells: each edge is +-res/2, plus
                    a systematic bias of about -1 cell (walls are inflated by one
                    cell; measured -0.05 m on the Scene A doorway)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, sin, sqrt

import numpy as np

from .uncertainty import AMBIGUOUS, LOST, BeliefSummary

CONFIRMED_SAFE = "CONFIRMED_SAFE"
CONFIRMED_UNSAFE = "CONFIRMED_UNSAFE"
UNCERTAIN = "UNCERTAIN"               # -> reinspect
UNVERIFIED = "UNVERIFIED_LOCALISATION"  # measurement taken while lost / ambiguous


# ----------------------------------------------------------------- geometry
def _rot(th):
    return np.array([[cos(th), -sin(th)], [sin(th), cos(th)]])


def _drot(th):
    return np.array([[-sin(th), -cos(th)], [cos(th), -sin(th)]])


def sensor_point_cov(p_robot, sigma_range=0.01, beam_step=np.deg2rad(1.0)):
    """Covariance of a LiDAR point in the robot frame.

    Along the beam: range noise.  Across the beam: a corner/edge is only known to
    lie between two beams -> uniform over r * beam_step -> variance (r*step)^2 / 12.
    """
    p = np.asarray(p_robot, float)
    r = np.hypot(*p)
    u = p / max(r, 1e-9)
    v = np.array([-u[1], u[0]])
    return sigma_range ** 2 * np.outer(u, u) + (r * beam_step) ** 2 / 12 * np.outer(v, v)


def point_to_map(pose_mean, pose_cov, p_robot, p_cov_robot=None):
    """Transform a robot-frame point to the map frame with first-order covariance."""
    x, y, th = pose_mean
    p = np.asarray(p_robot, float)
    m = np.array([x, y]) + _rot(th) @ p
    J = np.zeros((2, 3))
    J[:, :2] = np.eye(2)
    J[:, 2] = _drot(th) @ p
    cov = J @ np.asarray(pose_cov) @ J.T
    if p_cov_robot is not None:
        cov = cov + _rot(th) @ p_cov_robot @ _rot(th).T
    return m, cov


# ---------------------------------------------------------- uncertainty budget
@dataclass
class WidthEstimate:
    width: float                  # best estimate [m]
    sigma: float                  # 1-sigma of the symmetric (zero-mean) errors [m]
    budget: dict                  # source -> contribution [m] (edge_sampling: one-sided maximum)
    bias: float = 0.0             # known systematic offset already removed from ``width``
    overestimate_max: float = 0.0 # width may be too large by up to this much (one-sided)
    flags: list = field(default_factory=list)   # reasons not to trust it (e.g. data association)

    @property
    def dominant_source(self):
        return max(self.budget, key=self.budget.get)

    def interval(self, k_low=2.0, k_high=2.0):
        """Plausible range of the true width."""
        return (self.width - self.overestimate_max - k_low * self.sigma, self.width + k_high * self.sigma)


def width_from_scan_points(p_left, p_right, pose_left=None, pose_right=None,
                           sigma_range=0.01, beam_step=np.deg2rad(1.0)):
    """Width between two jamb points measured by the LiDAR (robot-frame coordinates).

    pose_left / pose_right: (mean, cov) of the robot pose when each point was
    measured.  Pass the same object (or None for both) when both points come from
    one scan: the pose error then cancels.
    """
    same_scan = pose_left is None or pose_right is None or pose_left is pose_right
    if same_scan:
        a, b = np.asarray(p_left, float), np.asarray(p_right, float)
        th = 0.0 if pose_left is None else pose_left[0][2]
        ca, cb = sensor_point_cov(a, sigma_range, beam_step), sensor_point_cov(b, sigma_range, beam_step)
        loc_var = 0.0
    else:
        a, ca_full = point_to_map(*pose_left, p_left)
        b, cb_full = point_to_map(*pose_right, p_right)
        loc_var = None
        ca = _rot(pose_left[0][2]) @ sensor_point_cov(p_left, sigma_range, beam_step) @ _rot(pose_left[0][2]).T
        cb = _rot(pose_right[0][2]) @ sensor_point_cov(p_right, sigma_range, beam_step) @ _rot(pose_right[0][2]).T
    d = b - a
    w = float(np.hypot(*d))
    u = d / max(w, 1e-9)
    # split the sensor covariance into its range and edge-sampling parts
    def parts(p):
        r = np.hypot(*p)
        ub = np.asarray(p) / max(r, 1e-9)
        vb = np.array([-ub[1], ub[0]])
        return ub, vb, r

    sens, edge_bias = 0.0, 0.0
    for side, (p, pose) in enumerate(((p_left, pose_left), (p_right, pose_right))):
        ub, vb, r = parts(np.asarray(p, float))
        R = _rot(0.0 if (same_scan or pose is None) else pose[0][2])
        ub, vb = R @ ub, R @ vb
        sens += (sigma_range * (u @ ub)) ** 2
        # If the robot is on the inner side of this jamb's end face (the face that
        # bounds the opening), beams hit that face and its position along the width
        # is measured directly -> no one-sided error for this jamb.
        p_arr = np.asarray(p, float)
        inward = u if side == 0 else -u
        sees_end_face = same_scan and float(-p_arr @ inward) > 0.0
        if not sees_end_face:
            edge_bias += 0.5 * r * beam_step * abs(u @ vb)
    if not same_scan:
        Ja = np.zeros((2, 3)); Ja[:, :2] = np.eye(2); Ja[:, 2] = _drot(pose_left[0][2]) @ np.asarray(p_left)
        Jb = np.zeros((2, 3)); Jb[:, :2] = np.eye(2); Jb[:, 2] = _drot(pose_right[0][2]) @ np.asarray(p_right)
        loc_var = float(u @ (Ja @ np.asarray(pose_left[1]) @ Ja.T + Jb @ np.asarray(pose_right[1]) @ Jb.T) @ u)
    # The closest LiDAR point to a jamb corner lies at or *beyond* the corner (unless
    # the jamb's end face is seen), so the raw width can only be too LARGE, by up to
    # one beam spacing per jamb.  This is the dangerous direction (a narrow door looks
    # wider -> false SAFE) and it repeats if we rescan from the same pose.  It is kept
    # out of the symmetric sigma and handled as a one-sided term in decide().
    overestimate_max = 2 * edge_bias
    budget = {"sensor": sqrt(sens), "edge_sampling": overestimate_max,
              "localisation": sqrt(max(loc_var, 0.0))}
    sigma = sqrt(sens + max(loc_var, 0.0))
    return WidthEstimate(w, sigma, budget, overestimate_max=overestimate_max)


def width_from_map(width_cells_m, resolution, sigma_pose_at_mapping=0.0, correct_bias=True):
    """Width read off the occupancy grid (distance between the free-space edges).

    Each wall edge is quantised to a cell (+-res/2, variance res^2/12 per edge) and
    the walls are inflated by about one cell overall, so the raw map width is about
    one cell too small (Scene A doorway: 1.15 m in the map vs 1.20 m true).
    sigma_pose_at_mapping: lateral pose error of SLAM when the walls were inserted.
    """
    bias = -resolution if correct_bias else 0.0
    w = width_cells_m - bias
    budget = {"map_quantisation": sqrt(2 * resolution ** 2 / 12),
              "localisation": sqrt(2) * sigma_pose_at_mapping}
    sigma = sqrt(sum(v ** 2 for v in budget.values()))
    return WidthEstimate(w, sigma, budget, bias=bias)


def fuse(estimates, consistency_k=3.0):
    """Combine estimates of the same passage (different viewpoints and/or map vs LiDAR).

    Error model of one estimate i:  width_i = W + e_i + b_i, with e_i ~ N(0, sigma_i^2)
    (symmetric) and b_i in [0, overestimate_max_i] (one-sided: a LiDAR width can only
    be too wide, because the nearest beam lands just past each jamb corner).

    * A map width (after the +1 cell correction) has overestimate_max = 0: its error is
      symmetric, so it is an ordinary measurement, not a bound.
    * A LiDAR width says "W is in [width - overestimate_max, width]", blurred by noise.

    The likelihoods of all estimates are multiplied on a fine grid of W (flat prior),
    so symmetric errors average out (sigma shrinks with every estimate) and one-sided
    errors are cut by whichever estimate bounds them best.  The result is reported
    as the posterior mean and standard deviation (overestimate_max = 0).

    v5 used min(width) as the fused upper bound, which treated a map width as a bound
    and let noise pull the result low (by ~0.57 sigma for two estimates); Yara spotted
    this (25 Nov).  If the estimates contradict each other beyond consistency_k sigma
    the result is flagged, so decide() asks for a reinspection instead of trusting it.
    """
    from scipy.stats import norm
    if len(estimates) == 1:
        return estimates[0]
    sig = np.array([max(e.sigma, 1e-4) for e in estimates])
    w = np.array([e.width for e in estimates])
    ov = np.array([max(e.overestimate_max, 0.0) for e in estimates])
    lo, hi = (w - ov).min() - 6 * sig.max(), w.max() + 6 * sig.max()
    W = np.linspace(lo, hi, int(np.ceil((hi - lo) / 2e-4)) + 1)
    logp = np.zeros_like(W)
    for wi, si, oi in zip(w, sig, ov):
        if oi > 1e-6:      # uniform over [wi - oi, wi] convolved with N(0, si^2)
            p = (norm.cdf((wi - W) / si) - norm.cdf((wi - oi - W) / si)) / oi
        else:
            p = norm.pdf((wi - W) / si) / si
        logp += np.log(np.maximum(p, 1e-300))
    p = np.exp(logp - logp.max())
    p /= p.sum()
    mean = float((p * W).sum())
    std = float(np.sqrt((p * (W - mean) ** 2).sum()))
    sigma_sym = float(np.sqrt(1 / (1 / sig ** 2).sum()))
    flags = [f for e in estimates for f in e.flags]
    # consistency: distance of the fused width from each estimate's interval, in sigma
    for wi, si, oi in zip(w, sig, ov):
        gap = max(mean - wi, (wi - oi) - mean, 0.0) / np.hypot(si, std)
        if gap > consistency_k:
            flags.append(f"estimates disagree ({wi:.3f} m is {gap:.1f} sigma from the fused {mean:.3f} m)")
            break
    budget = {}
    inv = 1 / sig ** 2
    for k in set().union(*[e.budget for e in estimates]):
        if k == "edge_sampling":
            continue
        budget[k] = float(np.sqrt(sum((inv[i] / inv.sum()) ** 2 * estimates[i].budget.get(k, 0.0) ** 2
                                      for i in range(len(estimates)))))
    budget["edge_sampling"] = float(np.sqrt(max(std ** 2 - sigma_sym ** 2, 0.0)))
    return WidthEstimate(mean, std, budget, overestimate_max=0.0, flags=flags)


# ------------------------------------------------------------------ decision
@dataclass
class DecisionPolicy:
    threshold: float            # robot width + 2 x clearance margin (team agreed: + 0.20 m)
    k_safe: float = 2.0         # need width - k_safe*sigma >= threshold to call it SAFE
    k_unsafe: float = 1.0       # need width + k_unsafe*sigma < threshold to call it UNSAFE
    # k_safe > k_unsafe on purpose: a false SAFE can cause a collision, a false
    # UNSAFE only costs a detour, so we demand more evidence before saying SAFE.


def decide(est: WidthEstimate, policy: DecisionPolicy, loc_status: str | None = None):
    """Return (label, reason).  UNCERTAIN means: reinspect from a new viewpoint."""
    if loc_status in (AMBIGUOUS, LOST):
        return UNVERIFIED, f"localisation {loc_status} when measured; re-measure after relocalising"
    if est.flags:
        return UNCERTAIN, "measurement failed checks: " + "; ".join(est.flags)
    lo = est.width - est.overestimate_max - policy.k_safe * est.sigma
    hi = est.width + policy.k_unsafe * est.sigma
    if lo >= policy.threshold:
        return CONFIRMED_SAFE, "safe even with pessimistic error"
    if hi < policy.threshold:
        return CONFIRMED_UNSAFE, "too narrow even with optimistic error (geometry, not noise)"
    return UNCERTAIN, f"within error band; dominant source: {est.dominant_source}"


def door_search_band(wall_half_thickness, pose_sigma_xy, margin=0.03):
    """Half-width of the window (across the door line) in which LiDAR points are
    attributed to the door.  The points are placed in the map with the ESTIMATED pose,
    so the window must grow with the localisation uncertainty: with a fixed window a
    few cm of pose error can push the true jamb points out and let other wall points
    in (seen in Scene B: a 0.46 m door measured as up to 0.74 m)."""
    return wall_half_thickness + 3.0 * pose_sigma_xy + margin


def association_check(p_a_map, p_b_map, door_axis, max_angle_deg=25.0):
    """The two jamb points should be lined up along the door (across the opening).
    Returns a list of failure reasons (empty = OK)."""
    d = np.asarray(p_b_map, float) - np.asarray(p_a_map, float)
    u = np.asarray(door_axis, float) / np.linalg.norm(door_axis)
    cosang = abs(d @ u) / max(np.linalg.norm(d), 1e-9)
    ang = float(np.degrees(np.arccos(min(1.0, cosang))))
    return [] if ang <= max_angle_deg else [f"jamb points not aligned with the door ({ang:.0f} deg)"]
