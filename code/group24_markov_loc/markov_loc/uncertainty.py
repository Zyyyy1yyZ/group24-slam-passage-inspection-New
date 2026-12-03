"""Turn a belief histogram into numbers the rest of the robot can act on.

Outputs
-------
* pose estimate (mean and MAP) with a 3x3 covariance over (x, y, theta)
* normalised entropy (0 = certain, 1 = uniform over free space)
* number of separate pose hypotheses (modes) and the mass of the main one
* a discrete status used by the decision logic:
    RELIABLE   - single tight mode; measurements taken now can be trusted
    DEGRADED   - single mode but wide; usable, but pose error must be added
                 to any measurement made now (reinspection candidate)
    AMBIGUOUS  - two or more far-apart hypotheses (e.g. symmetric rooms);
                 do not attach measurements to a map location
    LOST       - belief is spread out; stop and report failure if this persists
* consistency of an external pose (SLAM) with the belief (Mahalanobis test)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from math import pi

import numpy as np
from scipy import ndimage

RELIABLE, DEGRADED, AMBIGUOUS, LOST = "RELIABLE", "DEGRADED", "AMBIGUOUS", "LOST"


@dataclass
class StatusThresholds:
    reliable_sigma_xy: float = 0.10          # m   (largest std of position)
    reliable_sigma_theta: float = np.deg2rad(5.0)
    lost_sigma_xy: float = 0.50
    lost_main_mass: float = 0.30             # main mode holds less than this -> LOST
    mode_min_mass: float = 0.10              # a hypothesis must hold this much mass
    mode_separation: float = 0.50            # m, hypotheses closer than this are one mode
    slam_chi2: float = 11.34                 # chi2(3 dof, 0.99)
    degraded_fit_ratio: float = 0.70         # scans match the map clearly worse than usual


@dataclass
class BeliefSummary:
    x: float
    y: float
    theta: float
    cov: list                                # 3x3 over (x, y, theta)
    map_x: float
    map_y: float
    map_theta: float
    sigma_xy: float                          # sqrt of the largest eigenvalue of the xy covariance
    sigma_theta: float
    entropy: float                           # normalised 0..1
    n_modes: int
    main_mode_mass: float
    mode_centres: list = field(default_factory=list)   # [(x, y, mass), ...] main mode first
    status: str = LOST
    scan_fit: float = 1.0                    # 0..1, how well the latest scan matches the map
    injection: float = 0.0                   # recovery strength at this update (0 = none)
    recovery: str = "none"                   # none / local / global
    fit_ratio: float = 1.0                   # short-term / long-term scan fit (< 1 = worse than usual)

    def to_dict(self):
        d = asdict(self)
        d["sigma_theta_deg"] = float(np.rad2deg(self.sigma_theta))
        return d


def _circ_mean_std(angles, weights):
    w = weights / weights.sum()
    c, s = np.sum(w * np.cos(angles)), np.sum(w * np.sin(angles))
    mean = np.arctan2(s, c)
    R = min(max(np.hypot(c, s), 1e-12), 1.0)
    return mean, np.sqrt(-2.0 * np.log(R))


def _find_modes(loc, marginal_xy, th: StatusThresholds):
    """Cluster the xy marginal into separate hypotheses."""
    # merge cells closer than the separation distance by dilating the support
    support = marginal_xy >= 1e-3 * marginal_xy.max()
    radius = max(1, int(round(0.5 * th.mode_separation / loc.cell)))
    struct = ndimage.iterate_structure(ndimage.generate_binary_structure(2, 1), radius)
    grown = ndimage.binary_dilation(support, structure=struct)
    labels, n = ndimage.label(grown)
    modes = []
    for lab in range(1, n + 1):
        m = (labels == lab) & support
        mass = marginal_xy[m].sum()
        if mass <= 0:
            continue
        jj, ii = np.nonzero(m)
        w = marginal_xy[jj, ii]
        modes.append((float(np.sum(w * loc.xs[ii]) / mass), float(np.sum(w * loc.ys[jj]) / mass), float(mass)))
    modes.sort(key=lambda t: -t[2])
    return modes


def summarise(loc, thresholds: StatusThresholds | None = None, belief=None) -> BeliefSummary:
    """Summarise ``loc.belief`` (or an explicit belief array on the same grid)."""
    th = thresholds or StatusThresholds()
    bel = loc.belief if belief is None else belief
    # remove the uniform floor before measuring spread, so it does not inflate it
    n_free = loc.free_mask.sum() * loc.cfg.n_theta
    floor = loc.cfg.uniform_floor / n_free
    core = np.clip(bel - floor, 0, None)
    if core.sum() <= 0:
        core = bel.copy()
    core /= core.sum()

    marg_xy = core.sum(axis=0)
    marg_th = core.sum(axis=(1, 2))
    modes = _find_modes(loc, marg_xy, th)

    # statistics of the main mode only (a two-peaked belief has a meaningless mean)
    main_mass = modes[0][2] if modes else 0.0
    if modes:
        mx, my = modes[0][0], modes[0][1]
        dist = np.hypot(loc.xs[None, :] - mx, loc.ys[:, None] - my)
        near = dist <= max(th.mode_separation, 3 * loc.cell) * 2
        sel = core * near[None]
        if sel.sum() <= 0:
            sel = core
    else:
        sel = core
    sel = sel / sel.sum()
    wxy = sel.sum(axis=0)
    X, Y = np.meshgrid(loc.xs, loc.ys)
    mean_x, mean_y = float(np.sum(wxy * X)), float(np.sum(wxy * Y))
    wth = sel.sum(axis=(1, 2))
    mean_th, std_th = _circ_mean_std(loc.thetas, wth)

    # full 3x3 covariance (angles wrapped around the circular mean)
    dth = (loc.thetas - mean_th + pi) % (2 * pi) - pi
    D = [X - mean_x, Y - mean_y]
    cov = np.zeros((3, 3))
    for a in range(2):
        for b in range(2):
            cov[a, b] = np.sum(wxy * D[a] * D[b])
        cov[a, 2] = cov[2, a] = np.sum(sel * dth[:, None, None] * D[a][None])
    cov[2, 2] = np.sum(wth * dth ** 2)
    # discretisation: a cell is not a point, add the variance of a uniform cell
    cov[0, 0] += loc.cell ** 2 / 12
    cov[1, 1] += loc.cell ** 2 / 12
    cov[2, 2] += loc.dtheta ** 2 / 12
    sigma_xy = float(np.sqrt(np.linalg.eigvalsh(cov[:2, :2]).max()))
    sigma_th = float(np.sqrt(cov[2, 2]))

    # sub-cell refinement (scan matching around the peak) replaces the grid mean when it
    # belongs to the main hypothesis; the covariance stays the belief's (conservative)
    # Only when the belief is already tight and the refined pose agrees with its mean:
    # with a wide belief (few useful beams) a local scan match can lock onto a wrong
    # nearby fit, and the belief mean is the safer report.
    ref = getattr(loc, "refined_pose", None) if belief is None else None
    if (ref is not None and sigma_xy <= th.reliable_sigma_xy
            and np.hypot(ref[0] - mean_x, ref[1] - mean_y) <= 2 * sigma_xy + loc.cell / 2
            and abs((ref[2] - mean_th + pi) % (2 * pi) - pi) <= 2 * sigma_th + loc.dtheta / 2):
        mean_x, mean_y, mean_th = ref
    k, j, i = np.unravel_index(np.argmax(bel), bel.shape)
    p = bel[bel > 0]
    entropy = float(-(p * np.log(p)).sum() / np.log(n_free))

    big_modes = [m for m in modes if m[2] >= th.mode_min_mass]
    if main_mass < th.lost_main_mass or sigma_xy > th.lost_sigma_xy:
        status = LOST
    elif len(big_modes) >= 2:
        status = AMBIGUOUS
    elif (sigma_xy <= th.reliable_sigma_xy and sigma_th <= th.reliable_sigma_theta
          and getattr(loc, "fit_ratio", 1.0) >= th.degraded_fit_ratio):
        status = RELIABLE
    else:
        status = DEGRADED

    return BeliefSummary(
        x=mean_x, y=mean_y, theta=float(mean_th), cov=cov.tolist(),
        map_x=float(loc.xs[i]), map_y=float(loc.ys[j]), map_theta=float(loc.thetas[k]),
        sigma_xy=sigma_xy, sigma_theta=sigma_th, entropy=entropy,
        n_modes=len(big_modes), main_mode_mass=float(main_mass),
        mode_centres=[list(m) for m in modes[:4]], status=status,
        scan_fit=float(getattr(loc, "scan_fit", 1.0)), injection=float(getattr(loc, "injection", 0.0)),
        recovery=str(getattr(loc, "recovery_mode", "none")),
        fit_ratio=float(getattr(loc, "fit_ratio", 1.0)))


def mahalanobis_sq(summary: BeliefSummary, pose) -> float:
    """Squared Mahalanobis distance of an external pose (e.g. SLAM) from the belief."""
    d = np.array([pose[0] - summary.x, pose[1] - summary.y,
                  (pose[2] - summary.theta + pi) % (2 * pi) - pi])
    cov = np.array(summary.cov) + np.diag([1e-6, 1e-6, 1e-6])
    return float(d @ np.linalg.solve(cov, d))


def slam_consistent(summary: BeliefSummary, slam_pose, thresholds: StatusThresholds | None = None) -> bool:
    th = thresholds or StatusThresholds()
    return mahalanobis_sq(summary, slam_pose) <= th.slam_chi2
