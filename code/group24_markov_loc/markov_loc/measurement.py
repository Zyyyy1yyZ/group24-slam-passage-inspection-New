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
    end_face_seen: tuple = None   # v5.3 diagnostic: per jamb, end face seen (True/False/None)

    @property
    def dominant_source(self):
        return max(self.budget, key=self.budget.get)

    def interval(self, k_low=2.0, k_high=2.0):
        """Plausible range of the true width."""
        return (self.width - self.overestimate_max - k_low * self.sigma, self.width + k_high * self.sigma)


SIGMA_MODEL = 0.005   # v5.3: calibrated on 39 live Gazebo frames (26 Nov integration runs), see README 5d


def end_face_hits(p_left, p_right, scan_points, min_depth=0.03, max_depth=0.20, wall_reach=0.6,
                  wall_band=0.25, corner_gap=0.03, min_wall_points=3):
    """v5.3: check in the scan itself whether each jamb point lies on the jamb's end face.

    All points in the sensor frame (the sensor at the origin), from ONE scan.  For each
    jamb, the scan points on its own wall (beyond the jamb along the door axis, from
    corner_gap to wall_reach, within wall_band of the wall) give the wall front: the
    20th percentile of their distance along the wall normal (the front is the side
    nearest the sensor).  If the jamb point lies at least min_depth BEHIND that front,
    the beam went past the corner and hit the end face (the wall-thickness face that
    bounds the opening), so the point marks the opening edge directly.  A point more
    than max_depth behind the front (default 0.20 m: walls are 0.15 m thick) is not on
    the end face at all (e.g. a wall seen through the opening) -> False.
    Returns (hit_left, hit_right): True / False, or None when the jamb's wall is not
    seen well enough to decide (fewer than min_wall_points wall points).
    Uses no pose, so localisation error cannot fake a hit.
    """
    a, b = np.asarray(p_left, float), np.asarray(p_right, float)
    q = np.asarray(scan_points, float).reshape(-1, 2)
    q = q[np.all(np.isfinite(q), axis=1)]
    d = b - a
    w = float(np.hypot(*d))
    if w < 1e-6 or len(q) == 0:
        return None, None
    u = d / w
    n = np.array([-u[1], u[0]])
    if n @ ((a + b) / 2) < 0:          # normal pointing away from the sensor
        n = -n
    out = []
    for p, away in ((a, -u), (b, u)):
        along = (q - p) @ away
        across = (q - p) @ n
        wall = q[(along >= corner_gap) & (along <= wall_reach) & (np.abs(across) <= wall_band)]
        if len(wall) < min_wall_points:
            out.append(None)
            continue
        front = float(np.percentile(wall @ n, 20))
        depth = float(p @ n - front)
        out.append(bool(min_depth <= depth <= max_depth))
    return tuple(out)


def returns_inside_opening(p_left, p_right, scan_points, margin=0.04, band=0.04):
    """v5.3: number of scan returns lying ON the line between the two jamb points, inside
    the opening.  The opening is empty, so any such return means at least one chosen point
    is not the opening edge and the width is too large by more than the edge-sampling
    allowance (found on a 2.2 m view of B1 in the 23 Nov Scene B bag: 0.57 m measured for
    a 0.46 m door, with two wall returns inside the 'opening')."""
    a, b = np.asarray(p_left, float), np.asarray(p_right, float)
    q = np.asarray(scan_points, float).reshape(-1, 2)
    q = q[np.all(np.isfinite(q), axis=1)]
    d = b - a
    w = float(np.hypot(*d))
    if w < 2 * margin or len(q) == 0:
        return 0
    u = d / w
    n = np.array([-u[1], u[0]])
    along, across = (q - a) @ u, (q - a) @ n
    return int(np.sum((along > margin) & (along < w - margin) & (np.abs(across) <= band)))


def width_from_scan_points(p_left, p_right, pose_left=None, pose_right=None,
                           sigma_range=0.01, beam_step=np.deg2rad(1.0),
                           end_face_depth=0.10, min_incidence_cos=0.5,
                           scan_points=None, end_face_seen=None, sigma_model=SIGMA_MODEL,
                           door_axis=None):
    """Width between two jamb points measured by the LiDAR (robot-frame coordinates).

    pose_left / pose_right: (mean, cov) of the robot pose when each point was
    measured.  Pass the same object (or None for both) when both points come from
    one scan: the pose error then cancels.

    One-sided edge-sampling error (v5.2).  For each jamb:
    * its end face (the wall-thickness face bounding the opening) counts as *seen*
      only if the robot is on the side it faces AND the beams land on it densely
      enough: spacing along the face r*dtheta/|beam . door axis| <= end_face_depth/2
      (at least two beams on a face end_face_depth deep).  Then the jamb point is on
      the boundary itself and adds no over-estimate.
    * otherwise the nearest point lies on the wall face beyond the corner, by up to
      one hit spacing along that face, r*dtheta/|cos(incidence)| (larger when the wall
      is seen obliquely; the cosine is floored at min_incidence_cos).
    v5.1 accepted the end face whenever the robot was on its side, however far and
    oblique, and multiplied by the cosine instead of dividing: a 0.46 m door seen from
    2.1-2.4 m measured about 0.54 m with no over-estimate allowed, and was confirmed
    SAFE in 15 of 262 real Gazebo scans (Scene B rosbag, 26 Nov).
    end_face_depth: wall thickness to assume (Scenes B/C walls are 0.15 m; 0.10 m is
    the conservative default).

    v5.3 additions:
    scan_points: all points of the same scan (sensor frame).  If given, end_face_hits()
        checks for each jamb whether its point really lies on the end face; a jamb with a
        verified end-face hit gets no over-estimate allowance, a jamb verified NOT to be
        on its end face always gets it.  Only when the check cannot decide (wall not
        seen) is the v5.2 geometric prediction used.  On the 26 Nov live runs the v5.2
        prediction alone gave allowances of 15-65 mm for widths that were within 10 mm.
    end_face_seen: (bool|None, bool|None) to supply the check result directly.
    door_axis: unit vector along the opening (same frame as the points, same scan only).  If
        given, the width is the distance between the two points ALONG this axis.  Without it
        the straight-line distance is used, which is too large when the two points lie at
        different depths (e.g. a wall end and the near corner of an obstacle 0.2 m in front
        of the wall: C1 in Scene C, 0.50 m measured for 0.46 m).
    sigma_model: extra symmetric error (corner shape, simulated sensor, jamb choice),
        added in quadrature.  Calibrated so that the 2-sigma interval covers the
        design width on the live Gazebo frames (README section 5d).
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
    if door_axis is not None and same_scan:
        ax = np.asarray(door_axis, float)
        ax = ax / max(float(np.hypot(*ax)), 1e-9)
        if ax @ d < 0:
            ax = -ax
        w = float(ax @ d)
        u = ax
    # split the sensor covariance into its range and edge-sampling parts
    def parts(p):
        r = np.hypot(*p)
        ub = np.asarray(p) / max(r, 1e-9)
        vb = np.array([-ub[1], ub[0]])
        return ub, vb, r

    seen = [None, None] if end_face_seen is None else list(end_face_seen)
    extra_flags = []
    if scan_points is not None and same_scan:
        hits = end_face_hits(p_left, p_right, scan_points)
        seen = [s_ if s_ is not None else h for s_, h in zip(seen, hits)]
        inner = returns_inside_opening(p_left, p_right, scan_points)
        if inner:
            extra_flags.append(f"{inner} scan return(s) on the wall line inside the measured opening: "
                               "the jamb points are not the opening edges")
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
        faces_robot = float(-p_arr @ inward) > 0.0
        face_spacing = r * beam_step / max(abs(ub @ u), 1e-6)      # hit spacing along the end face
        sees_end_face = same_scan and faces_robot and face_spacing <= end_face_depth / 2
        if seen[side] is not None:                 # v5.3: verified in the scan itself
            sees_end_face = bool(seen[side])
        if not sees_end_face:
            edge_bias += r * beam_step / max(abs(u @ vb), min_incidence_cos)   # hit spacing along the wall
    if not same_scan:
        Ja = np.zeros((2, 3)); Ja[:, :2] = np.eye(2); Ja[:, 2] = _drot(pose_left[0][2]) @ np.asarray(p_left)
        Jb = np.zeros((2, 3)); Jb[:, :2] = np.eye(2); Jb[:, 2] = _drot(pose_right[0][2]) @ np.asarray(p_right)
        loc_var = float(u @ (Ja @ np.asarray(pose_left[1]) @ Ja.T + Jb @ np.asarray(pose_right[1]) @ Jb.T) @ u)
    # The closest LiDAR point to a jamb corner lies at or *beyond* the corner (unless
    # the jamb's end face is seen), so the raw width can only be too LARGE, by up to
    # one hit spacing per jamb.  This is the dangerous direction (a narrow door looks
    # wider -> false SAFE) and it repeats if we rescan from the same pose.  It is kept
    # out of the symmetric sigma and handled as a one-sided term in decide().
    overestimate_max = edge_bias
    budget = {"sensor": sqrt(sens), "edge_sampling": overestimate_max,
              "localisation": sqrt(max(loc_var, 0.0)), "model": float(sigma_model)}
    sigma = sqrt(sens + max(loc_var, 0.0) + sigma_model ** 2)
    return WidthEstimate(w, sigma, budget, overestimate_max=overestimate_max,
                         flags=extra_flags, end_face_seen=tuple(seen))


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
