"""Grid-based (discrete) Markov localisation.

Implements the Bayes filter of Lecture 3 / Fox, Burgard & Thrun (1999) on a
3-D histogram over (theta, y, x):

    predict : bel_bar(s') = sum_s p(s' | s, u) bel(s)      (odometry motion model)
    correct : bel(s)      = eta * p(z | s, m) * bel_bar(s)  (likelihood-field sensor model)

The belief lives on a coarse copy of the SLAM occupancy grid (``stride`` map
cells per belief cell) with ``n_theta`` heading bins.  Everything is numpy;
there is no ROS dependency in this file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, ceil, cos, hypot, pi, sin

import numpy as np
from scipy import ndimage

from .grid_map import GridMap


def wrap(a):
    return (np.asarray(a) + pi) % (2 * pi) - pi


@dataclass
class LocaliserConfig:
    # belief grid
    stride: int = 2                 # map cells per belief cell (0.05 m map -> 0.10 m)
    n_theta: int = 72               # heading bins (5 degrees)
    min_clearance: float = 0.08     # robot centre cannot be closer than this to a wall [m]
    # odometry motion model (Thrun et al., Probabilistic Robotics, Table 5.6)
    alpha1: float = 0.05            # rot noise from rot
    alpha2: float = 0.02            # rot noise from trans  [rad^2 / m^2]
    alpha3: float = 0.05            # trans noise from trans
    alpha4: float = 0.01            # trans noise from rot  [m^2 / rad^2]
    sigma_xy_floor: float = 0.02    # extra per-update diffusion [m]
    sigma_theta_floor: float = np.deg2rad(1.0)
    # likelihood-field sensor model
    sigma_hit: float = 0.10         # [m]; > map resolution to absorb discretisation
    z_hit: float = 0.90
    z_rand: float = 0.10
    p_unknown_hit: float = 0.9      # endpoint in unknown space: fraction of the peak.
    # Nearly neutral: during exploration the space ahead is still unknown, and a penalty
    # there makes poses that look back into the mapped area win (Gazebo Scene C, 23 Nov).
    # For planning on a *finished* map (localisability.py) unknown space is outside the
    # building, and a stronger penalty is right:
    p_unknown_finished_map: float = 0.25
    n_beams: int = 60               # beams used per update (evenly subsampled)
    max_range: float = 3.5          # [m] beams at or beyond this are discarded
    min_range: float = 0.12
    likelihood_weight: float = 0.25 # tempering exponent; beams are not independent
    uniform_floor: float = 1e-12    # numerical floor only
    # recovery from kidnapping / gross failure (Augmented MCL idea, Thrun Table 8.3):
    # inject uniform mass when the short-term scan fit drops below the long-term one
    alpha_slow: float = 0.01
    alpha_fast: float = 0.3
    min_beams_for_fit: int = 10
    injection_ratio: float = 0.6    # recovery only if short-term fit < 60 % of long-term fit
    max_injection: float = 0.2
    # two-stage recovery: most failures (wheel slip, bump) are local, so first
    # widen the belief locally; inject globally only if the fit stays bad
    local_recovery_sigma_xy: float = 0.35
    local_recovery_sigma_theta: float = np.deg2rad(25)
    global_after_bad_updates: int = 3
    # position tracking vs global localisation (Thrun ch. 7): while tracking, the
    # belief is kept inside this radius around its peak, so a far-away look-alike
    # pose (Scene A is point-symmetric) cannot slowly collect mass.  Global
    # localisation is used after reset_uniform() and after a global recovery,
    # until the belief has converged again.
    tracking_window: float = 1.5            # m; None = always global
    # While tracking, the window is centred on the *predicted* belief (prior), not on
    # the posterior, and heading is gated too: one scan can no longer move the estimate
    # to a look-alike pose that is turned round (Gazebo Scene C, 23 Nov: 180 deg flip
    # 1.4 m back along the start corridor while the map ahead was still unknown).
    heading_window: float = np.deg2rad(60)  # rad; None = no heading gate
    converged_mass: float = 0.95
    # sub-cell refinement: after each correction, a small continuous scan-matching
    # search around the belief peak gives the reported pose below the 0.10 m / 5 deg
    # grid resolution (the belief itself stays on the grid)
    refine: bool = True
    refine_min_valid_frac: float = 0.33     # only with enough returns: a sparse scan can
                                            # lock the local search onto a wrong nearby fit
    # lidar mounting in base frame
    lidar_x: float = 0.0
    lidar_y: float = 0.0
    lidar_yaw: float = 0.0


class MarkovLocaliser:
    def __init__(self, grid: GridMap, config: LocaliserConfig | None = None):
        self.cfg = config or LocaliserConfig()
        self.thetas = -pi + (np.arange(self.cfg.n_theta) + 0.5) * (2 * pi / self.cfg.n_theta)
        self.dtheta = 2 * pi / self.cfg.n_theta
        self.belief = None
        self.global_mode = True
        self.w_slow = self.w_fast = None
        self.scan_fit, self.injection, self._last_n_beams = 1.0, 0.0, 0
        self.bad_updates, self.recovery_mode, self.fit_ratio = 0, "none", 1.0
        self.refined_pose, self._last_scan = None, None
        self._build_map(grid)
        self.reset_uniform()

    # ============================================================ map setup
    def _build_map(self, grid: GridMap):
        cfg, s = self.cfg, self.cfg.stride
        self.grid = grid
        self.res = grid.resolution
        self.cell = s * grid.resolution                  # belief cell size [m]
        self.ny, self.nx = ceil(grid.height / s), ceil(grid.width / s)

        # distance to the nearest occupied cell, in metres
        if grid.occupied.any():
            dist = ndimage.distance_transform_edt(~grid.occupied) * grid.resolution
        else:
            dist = np.full(grid.occupied.shape, 1e3)
        self.dist = dist

        # log-likelihood field for a single beam endpoint
        peak = cfg.z_hit + cfg.z_rand
        field_ = cfg.z_hit * np.exp(-0.5 * (dist / cfg.sigma_hit) ** 2) + cfg.z_rand
        # unknown cells.  Two kinds:
        # * unexplored space connected to the mapped free space (open frontiers during
        #   exploration): an endpoint there is nearly neutral (p_unknown_hit), otherwise
        #   poses that look back into the mapped area beat the true pose looking into new
        #   space (Gazebo Scene C, 23 Nov);
        # * unknown space sealed off by walls (behind walls, outside the building) and
        #   outside the map: an endpoint there is unlikely (p_unknown_finished_map), which
        #   keeps global localisation and unmapped obstacles well behaved.
        lab, _ = ndimage.label(~grid.occupied)
        open_ids = np.unique(lab[grid.free])
        frontier = grid.unknown & np.isin(lab, open_ids[open_ids > 0])
        sealed = grid.unknown & ~frontier
        field_[frontier] = np.maximum(field_[frontier], cfg.p_unknown_hit * peak)
        field_[sealed] = np.maximum(field_[sealed], cfg.p_unknown_finished_map * peak)
        log_unknown = np.log(cfg.p_unknown_finished_map * peak)
        self.pad = int(ceil(cfg.max_range / grid.resolution)) + 2 * s + 4
        self.log_field = np.pad(np.log(field_), self.pad, constant_values=log_unknown)

        # which belief cells may contain the robot centre
        H, W = self.ny * s, self.nx * s
        free = np.zeros((H, W), bool)
        free[:grid.height, :grid.width] = grid.free
        free_frac = free.reshape(self.ny, s, self.nx, s).mean(axis=(1, 3))
        d = np.zeros((H, W))
        d[:grid.height, :grid.width] = dist
        clearance = d.reshape(self.ny, s, self.nx, s).min(axis=(1, 3))
        self.free_mask = (free_frac >= 0.5) & (clearance >= cfg.min_clearance)
        if not self.free_mask.any():
            self.free_mask = free_frac >= 0.5

        # world coordinates of belief cell centres
        self.xs = grid.origin[0] + (np.arange(self.nx) + 0.5) * self.cell
        self.ys = grid.origin[1] + (np.arange(self.ny) + 0.5) * self.cell

    def set_map(self, grid: GridMap):
        """Swap in an updated SLAM map while keeping the current belief.

        The belief is resampled by world coordinates, so a map that grew or whose
        origin moved is handled.  Mass on cells that are no longer free is dropped.
        """
        old_bel, old_xs, old_ys, old_cell = self.belief, self.xs, self.ys, self.cell
        self._build_map(grid)
        ci = np.round((self.xs - old_xs[0]) / old_cell).astype(int)
        cj = np.round((self.ys - old_ys[0]) / old_cell).astype(int)
        vi = (ci >= 0) & (ci < old_bel.shape[2])
        vj = (cj >= 0) & (cj < old_bel.shape[1])
        new = np.zeros((self.cfg.n_theta, self.ny, self.nx))
        jj, ii = np.where(vj)[0], np.where(vi)[0]
        new[:, jj[:, None], ii[None, :]] = old_bel[:, cj[jj][:, None], ci[ii][None, :]]
        self.belief = new
        self._finish(new)

    # ======================================================= initialisation
    def reset_uniform(self):
        bel = np.broadcast_to(self.free_mask, (self.cfg.n_theta, self.ny, self.nx)).astype(float)
        self.belief = bel / bel.sum()
        self.global_mode = True

    def reset_gaussian(self, x, y, theta, sigma_xy=0.10, sigma_theta=np.deg2rad(10)):
        gx = np.exp(-0.5 * ((self.xs - x) / sigma_xy) ** 2)
        gy = np.exp(-0.5 * ((self.ys - y) / sigma_xy) ** 2)
        gt = np.exp(-0.5 * (wrap(self.thetas - theta) / sigma_theta) ** 2)
        bel = gt[:, None, None] * gy[None, :, None] * gx[None, None, :] * self.free_mask
        if bel.sum() <= 0:
            self.reset_uniform()
            return
        self.belief = bel / bel.sum()
        self.global_mode = False

    # ===================================================== prediction step
    @staticmethod
    def odometry_to_motion(prev, cur):
        """(x, y, theta) odometry poses -> (rot1, trans, rot2), Thrun Table 5.5."""
        dx, dy = cur[0] - prev[0], cur[1] - prev[1]
        trans = hypot(dx, dy)
        if trans < 1e-4:
            return 0.0, 0.0, float(wrap(cur[2] - prev[2]))
        rot1 = float(wrap(atan2(dy, dx) - prev[2]))
        if abs(rot1) > pi / 2:                     # driving backwards
            rot1, trans = float(wrap(rot1 - pi)), -trans
        rot2 = float(wrap(cur[2] - prev[2] - rot1))
        return rot1, trans, rot2

    def predict(self, rot1, trans, rot2):
        cfg = self.cfg
        rs, cs = self._active_box(margin=0.6 + abs(trans))
        full = self.belief
        bel = full[:, rs, cs]
        # 1) deterministic part: move every heading layer along its own direction
        moved = np.empty_like(bel)
        for k, th in enumerate(self.thetas):
            shift_x = trans * cos(th + rot1) / self.cell
            shift_y = trans * sin(th + rot1) / self.cell
            if abs(shift_x) < 1e-6 and abs(shift_y) < 1e-6:
                moved[k] = bel[k]
            else:
                moved[k] = ndimage.shift(bel[k], (shift_y, shift_x), order=1,
                                         mode="constant", cval=0.0, prefilter=False)
        # rotate headings by rot1 + rot2 (linear split between neighbouring bins)
        steps = (rot1 + rot2) / self.dtheta
        n0 = int(np.floor(steps))
        frac = steps - n0
        moved = (1 - frac) * np.roll(moved, n0, axis=0) + frac * np.roll(moved, n0 + 1, axis=0)

        # 2) stochastic part: Gaussian noise whose size follows the motion
        rot_sq = rot1 ** 2 + rot2 ** 2
        sig_rot = np.sqrt(cfg.alpha1 * rot_sq + cfg.alpha2 * trans ** 2 + cfg.sigma_theta_floor ** 2)
        sig_tr = np.sqrt(cfg.alpha3 * trans ** 2 + cfg.alpha4 * rot_sq + cfg.sigma_xy_floor ** 2)
        moved = ndimage.gaussian_filter(
            moved, sigma=(sig_rot / self.dtheta, sig_tr / self.cell, sig_tr / self.cell),
            mode=("wrap", "constant", "constant"), truncate=3.0)
        out = np.zeros_like(full)
        out[:, rs, cs] = moved
        self._finish(out)
        self.refined_pose = None             # valid only right after a correction

    # ===================================================== correction step
    def scan_log_likelihood(self, ranges, angles):
        """log p(z | x, y, theta, map) for every belief state (before tempering)."""
        cfg, s, res, pad = self.cfg, self.cfg.stride, self.res, self.pad
        ranges = np.asarray(ranges, float)
        angles = np.asarray(angles, float)
        ok = np.isfinite(ranges) & (ranges > cfg.min_range) & (ranges < cfg.max_range * 0.999)
        r, a = ranges[ok], angles[ok]
        self._last_n_beams = min(r.size, cfg.n_beams)
        self._last_valid_frac = r.size / max(ranges.size, 1)
        if r.size == 0:
            return np.zeros_like(self.belief)
        if r.size > cfg.n_beams:
            pick = np.linspace(0, r.size - 1, cfg.n_beams).round().astype(int)
            r, a = r[pick], a[pick]
        self._last_scan = (r, a)

        out = np.zeros_like(self.belief)
        rs, cs = self._active_box()
        nyb, nxb = rs.stop - rs.start, cs.stop - cs.start
        H, W = s * nyb, s * nxb
        r0, c0 = s * rs.start, s * cs.start
        for k, th in enumerate(self.thetas):
            ex = cfg.lidar_x * cos(th) - cfg.lidar_y * sin(th) + r * np.cos(th + cfg.lidar_yaw + a)
            ey = cfg.lidar_x * sin(th) + cfg.lidar_y * cos(th) + r * np.sin(th + cfg.lidar_yaw + a)
            # belief cell centre sits at fine index (i*s + s/2) -> endpoint fine index offsets
            ox = np.floor(s / 2 + ex / res).astype(int) + pad
            oy = np.floor(s / 2 + ey / res).astype(int) + pad
            acc = out[k, rs, cs]
            for bx, by in zip(ox + c0, oy + r0):
                acc += self.log_field[by:by + H:s, bx:bx + W:s]
        if nyb < self.ny or nxb < self.nx:
            # outside the active region the belief is zero; give it the worst score seen
            mask = np.ones((self.ny, self.nx), bool)
            mask[rs, cs] = False
            out[:, mask] = out[:, rs, cs].min()
        return out

    def correct(self, ranges, angles):
        cfg = self.cfg
        raw = self.scan_log_likelihood(ranges, angles)
        n = max(self._last_n_beams, 1)
        # scan fit = expected per-beam likelihood under the predicted belief, scaled to 0..1
        peak = cfg.z_hit + cfg.z_rand
        fit = float(np.sum(self.belief * np.exp(raw / n)) / peak) if self._last_n_beams else 1.0
        self.scan_fit = fit
        if self._last_n_beams >= cfg.min_beams_for_fit:   # too few beams = no evidence
            if self.w_slow is None:
                self.w_slow = self.w_fast = fit
            else:
                self.w_slow += cfg.alpha_slow * (fit - self.w_slow)
                self.w_fast += cfg.alpha_fast * (fit - self.w_fast)
        ratio = 1.0 if self.w_slow is None else self.w_fast / max(self.w_slow, 1e-12)
        self.fit_ratio = ratio
        # dead band: ordinary dips (e.g. looking through a doorway) must not trigger
        # global injection, because in a symmetric map that seeds the "twin" pose
        inject = min(cfg.max_injection, max(0.0, 1.0 - ratio / cfg.injection_ratio))
        self.injection = inject
        self.bad_updates = self.bad_updates + 1 if inject > 0 else 0
        self.recovery_mode = "none"
        prior = self.belief
        if inject > 0:
            if self.bad_updates < cfg.global_after_bad_updates:
                wide = ndimage.gaussian_filter(
                    prior, sigma=(cfg.local_recovery_sigma_theta / self.dtheta,
                                  cfg.local_recovery_sigma_xy / self.cell, cfg.local_recovery_sigma_xy / self.cell),
                    mode=("wrap", "constant", "constant"), truncate=3.0)
                wide *= self.free_mask[None]
                wide /= max(wide.sum(), 1e-300)
                lam = min(1.0, 3 * inject)
                prior = (1 - lam) * prior + lam * wide
                self.recovery_mode = "local"
            else:
                uni = self.free_mask[None] / (self.free_mask.sum() * cfg.n_theta)
                prior = (1 - inject) * prior + inject * uni
                self.recovery_mode = "global"
                self.global_mode = True
        # gate the posterior around the predicted pose (tracking only, not after a
        # global recovery, which deliberately re-opens the whole map)
        if not getattr(self, "global_mode", True) and self.recovery_mode != "global":
            self._gate = self._gate_from(prior)
        loglik = raw * cfg.likelihood_weight
        self.last_loglik = loglik
        with np.errstate(divide="ignore"):
            logpost = np.log(prior) + loglik
        logpost[:, ~self.free_mask] = -np.inf
        logpost -= logpost.max()
        self._finish(np.exp(logpost))
        self.refined_pose = self.refine_peak() if cfg.refine else None

    # ------------------------------------------------------------- helpers
    def _window(self, bel, centre=None):
        """Free cells within tracking_window of the peak of the xy marginal
        (or of a given centre (j, i))."""
        if centre is None:
            marg = bel.sum(axis=0)
            j, i = np.unravel_index(np.argmax(marg), marg.shape)
        else:
            j, i = centre
        d = np.hypot(self.xs[None, :] - self.xs[i], self.ys[:, None] - self.ys[j])
        return (d <= self.cfg.tracking_window) & self.free_mask

    def _gate_from(self, bel):
        """Centre of the tracking gate taken from a (predicted) belief."""
        marg = bel.sum(axis=0)
        j, i = np.unravel_index(np.argmax(marg), marg.shape)
        hk = bel.sum(axis=(1, 2))
        # circular mean heading of the predicted belief
        th = float(np.arctan2((hk * np.sin(self.thetas)).sum(), (hk * np.cos(self.thetas)).sum()))
        return (j, i, th)

    def _finish(self, bel):
        bel = np.where(self.free_mask[None], bel, 0.0)
        total = bel.sum()
        if not np.isfinite(total) or total <= 0:
            self.reset_uniform()
            return
        bel = bel / total
        support = np.broadcast_to(self.free_mask[None], bel.shape)
        gate = getattr(self, "_gate", None)
        self._gate = None
        if self.cfg.tracking_window:
            if getattr(self, "global_mode", True):
                win = self._window(bel)
                if bel[:, win].sum() >= self.cfg.converged_mass:
                    self.global_mode = False          # converged: switch to tracking
            if not self.global_mode:
                win = self._window(bel, None if gate is None else gate[:2])
                sup = np.broadcast_to(win[None], bel.shape)
                if gate is not None and self.cfg.heading_window:
                    dth = np.abs((self.thetas - gate[2] + pi) % (2 * pi) - pi)
                    sup = sup & (dth <= self.cfg.heading_window)[:, None, None]
                gated = np.where(sup, bel, 0.0)
                if gated.sum() > 0:
                    support, bel = sup, gated / gated.sum()
                else:                                 # nothing left inside: fall back
                    support = np.broadcast_to(self._window(bel)[None], bel.shape)
                    bel = np.where(support, bel, 0.0)
                    bel /= bel.sum()
        n_sup = support.sum()
        eps = self.cfg.uniform_floor
        self.belief = (1 - eps) * bel + eps * support / n_sup

    # ------------------------------------------------------------ active region
    def _active_box(self, margin=0.6):
        """Slices (rows, cols) that can hold belief mass at this step.  While tracking,
        the belief lives inside the 1.5 m window, so prediction and the scan likelihood
        only need that window plus a motion margin: 5-10x less work on large maps
        (Scene C). Global mode and global recovery use the whole map."""
        if getattr(self, "global_mode", True) or not self.cfg.tracking_window:
            return slice(0, self.ny), slice(0, self.nx)
        marg = self.belief.sum(axis=0)
        rows = np.nonzero((marg > 0).any(axis=1))[0]
        cols = np.nonzero((marg > 0).any(axis=0))[0]
        if rows.size == 0:
            return slice(0, self.ny), slice(0, self.nx)
        m = int(np.ceil(margin / self.cell))
        return (slice(max(rows[0] - m, 0), min(rows[-1] + m + 1, self.ny)),
                slice(max(cols[0] - m, 0), min(cols[-1] + m + 1, self.nx)))

    # ------------------------------------------------------- sub-cell refinement
    def scan_score(self, x, y, th):
        """Sum of log-likelihoods of the last scan for continuous poses (bilinear lookup).
        x, y, th: arrays of the same shape."""
        r, a = self._last_scan
        cfg, res, pad = self.cfg, self.res, self.pad
        x, y, th = (np.asarray(v, float)[..., None] for v in (x, y, th))
        sx = x + cfg.lidar_x * np.cos(th) - cfg.lidar_y * np.sin(th)
        sy = y + cfg.lidar_x * np.sin(th) + cfg.lidar_y * np.cos(th)
        ex = sx + r * np.cos(th + cfg.lidar_yaw + a)
        ey = sy + r * np.sin(th + cfg.lidar_yaw + a)
        ci = (ex - self.grid.origin[0]) / res - 0.5 + pad
        cj = (ey - self.grid.origin[1]) / res - 0.5 + pad
        vals = ndimage.map_coordinates(self.log_field, [cj.ravel(), ci.ravel()], order=1, mode="nearest")
        return vals.reshape(ci.shape).sum(axis=-1)

    def refine_peak(self):
        """Coarse-to-fine local search around the belief peak (continuous pose)."""
        if getattr(self, "_last_scan", None) is None or self._last_scan[0].size < self.cfg.min_beams_for_fit:
            return None
        if getattr(self, "_last_valid_frac", 1.0) < self.cfg.refine_min_valid_frac:
            return None
        k, j, i = np.unravel_index(np.argmax(self.belief), self.belief.shape)
        best = (float(self.xs[i]), float(self.ys[j]), float(self.thetas[k]))
        for span_xy, step_xy, span_th, step_th in ((0.08, 0.02, np.deg2rad(4), np.deg2rad(1)),
                                                   (0.02, 0.005, np.deg2rad(1), np.deg2rad(0.25))):
            d = np.arange(-span_xy, span_xy + 1e-9, step_xy)
            t = np.arange(-span_th, span_th + 1e-9, step_th)
            DX, DY, DT = np.meshgrid(d, d, t, indexing="ij")
            sc = self.scan_score(best[0] + DX, best[1] + DY, best[2] + DT)
            m = np.unravel_index(np.argmax(sc), sc.shape)
            best = (best[0] + DX[m], best[1] + DY[m], float(wrap(best[2] + DT[m])))
        return best

    def state_to_pose(self, k, j, i):
        return float(self.xs[i]), float(self.ys[j]), float(self.thetas[k])
