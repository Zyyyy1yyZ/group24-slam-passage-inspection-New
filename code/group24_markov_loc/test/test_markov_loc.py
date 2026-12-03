"""Unit tests: python -m pytest test -q   (no ROS needed)."""
import os
import sys
from math import pi
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from markov_loc.grid_map import GridMap
from markov_loc.localiser import MarkovLocaliser, LocaliserConfig, wrap
from markov_loc.uncertainty import summarise, mahalanobis_sq, RELIABLE, AMBIGUOUS, LOST
from markov_loc.measurement import (width_from_scan_points, width_from_map, fuse, decide, DecisionPolicy,
                                    CONFIRMED_SAFE, CONFIRMED_UNSAFE, UNCERTAIN, UNVERIFIED)
from markov_loc.localisability import predict_pose_uncertainty, score_viewpoints
from markov_loc import ros_conversions as rc
from sim.scene_a import Lidar, boxes_map_frame, DOORWAY_CENTRE_MAP

MAP = os.path.join(ROOT, "data", "map.yaml")


@pytest.fixture(scope="module")
def grid():
    return GridMap.from_yaml(MAP)


def box_grid(w=60, h=40, res=0.05):
    """Empty rectangular room with 1-cell walls."""
    occ = np.zeros((h, w), bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    return GridMap(occ, ~occ, res, (0.0, 0.0))


# ------------------------------------------------------------------ grid map
def test_map_loads(grid):
    assert (grid.height, grid.width) == (99, 159)
    assert grid.resolution == pytest.approx(0.05)
    assert grid.free.sum() > 10000 and grid.occupied.sum() > 500


def test_world_cell_roundtrip(grid):
    r, c = grid.world_to_cell(1.234, -0.567)
    x, y = grid.cell_to_world(r, c)
    assert abs(x - 1.234) <= grid.resolution / 2 + 1e-9
    assert abs(y + 0.567) <= grid.resolution / 2 + 1e-9


def test_raycast_hits_wall():
    g = box_grid()
    r = g.raycast(1.5, 1.0, np.array([0.0, pi]), 5.0)
    assert r[0] == pytest.approx(3.0 - 0.05 - 1.5, abs=0.05)    # east wall inner face at 2.95
    assert r[1] == pytest.approx(1.5 - 0.05, abs=0.05)


# ----------------------------------------------------------------- localiser
def test_odometry_to_motion():
    rot1, tr, rot2 = MarkovLocaliser.odometry_to_motion((0, 0, 0), (1, 0, 0))
    assert (rot1, tr, rot2) == pytest.approx((0, 1, 0))
    rot1, tr, rot2 = MarkovLocaliser.odometry_to_motion((0, 0, 0), (-0.5, 0, 0))   # reversing
    assert tr == pytest.approx(-0.5) and abs(rot1) < 1e-9 and abs(rot2) < 1e-9
    rot1, tr, rot2 = MarkovLocaliser.odometry_to_motion((0, 0, 0), (0, 0, 0.3))
    assert tr == 0 and rot2 == pytest.approx(0.3)


def test_belief_stays_normalised(grid):
    loc = MarkovLocaliser(grid)
    loc.reset_gaussian(0, 0, 0)
    loc.predict(0.1, 0.3, -0.05)
    assert loc.belief.sum() == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    lid = Lidar()
    loc.correct(lid.scan(boxes_map_frame(), (0.3, 0.03, 0.05), rng), lid.angles)
    assert loc.belief.sum() == pytest.approx(1.0)
    assert np.all(loc.belief[:, ~loc.free_mask] < 1e-12)


def test_prediction_moves_belief():
    g = box_grid(w=120, h=80)
    loc = MarkovLocaliser(g, LocaliserConfig(tracking_window=None))
    loc.reset_gaussian(2.0, 2.0, 0.0, sigma_xy=0.05, sigma_theta=np.deg2rad(3))
    loc.predict(0.0, 1.0, pi / 2)
    s = summarise(loc)
    assert s.x == pytest.approx(3.0, abs=0.1)
    assert s.y == pytest.approx(2.0, abs=0.1)
    assert float(wrap(s.theta - pi / 2)) == pytest.approx(0.0, abs=np.deg2rad(6))


def test_correction_finds_pose(grid):
    """One scan from a uniform prior puts the true pose (or its symmetric twin) on top."""
    loc = MarkovLocaliser(grid)
    rng = np.random.default_rng(1)
    lid = Lidar()
    true = (1.0, -1.0, 0.7)
    loc.correct(lid.scan(boxes_map_frame(), true, rng), lid.angles)
    cx, cy = DOORWAY_CENTRE_MAP
    twin = (2 * cx - true[0], 2 * cy - true[1])
    s = summarise(loc)
    d_true = np.hypot(s.map_x - true[0], s.map_y - true[1])
    d_twin = np.hypot(s.map_x - twin[0], s.map_y - twin[1])
    assert min(d_true, d_twin) < 0.15


def test_set_map_keeps_world_position(grid):
    loc = MarkovLocaliser(grid)
    loc.reset_gaussian(1.0, 1.0, 0.0, sigma_xy=0.05)
    before = summarise(loc)
    # same map, padded by 10 cells on the left/bottom (origin moves)
    pad = 10
    occ = np.pad(grid.occupied, ((pad, 0), (pad, 0)))
    free = np.pad(grid.free, ((pad, 0), (pad, 0)))
    g2 = GridMap(occ, free, grid.resolution, (grid.origin[0] - pad * grid.resolution,
                                              grid.origin[1] - pad * grid.resolution))
    loc.set_map(g2)
    after = summarise(loc)
    assert after.x == pytest.approx(before.x, abs=0.06)
    assert after.y == pytest.approx(before.y, abs=0.06)


# --------------------------------------------------------------- uncertainty
def test_gaussian_sigma_reported():
    g = box_grid(w=120, h=80)
    loc = MarkovLocaliser(g, LocaliserConfig(tracking_window=None))
    loc.reset_gaussian(3.0, 2.0, 0.0, sigma_xy=0.30, sigma_theta=np.deg2rad(20))
    s = summarise(loc)
    assert s.sigma_xy == pytest.approx(0.30, rel=0.2)
    assert s.status != RELIABLE


def test_two_modes_is_ambiguous():
    g = box_grid(w=120, h=80)
    loc = MarkovLocaliser(g, LocaliserConfig(tracking_window=None))
    loc.reset_gaussian(1.0, 2.0, 0.0, sigma_xy=0.05)
    a = loc.belief.copy()
    loc.reset_gaussian(5.0, 2.0, 0.0, sigma_xy=0.05)
    loc.belief = 0.5 * a + 0.5 * loc.belief
    s = summarise(loc)
    assert s.status == AMBIGUOUS and s.n_modes == 2


def test_uniform_is_lost(grid):
    loc = MarkovLocaliser(grid)
    loc.reset_uniform()
    assert summarise(loc).status == LOST


def test_mahalanobis(grid):
    loc = MarkovLocaliser(grid)
    loc.reset_gaussian(0.0, 0.0, 0.0, sigma_xy=0.1)
    s = summarise(loc)
    assert mahalanobis_sq(s, (s.x, s.y, s.theta)) == pytest.approx(0.0, abs=1e-6)
    assert mahalanobis_sq(s, (s.x + 1.0, s.y, s.theta)) > 11.34


# --------------------------------------------------------------- measurement
def test_same_scan_width_ignores_pose_error():
    pose = ((0.0, 0.0, 0.0), np.diag([0.04, 0.04, 0.01]))
    est = width_from_scan_points([2.0, 0.6], [2.0, -0.6], pose, pose)
    assert est.width == pytest.approx(1.2)
    assert est.budget["localisation"] == 0.0


def test_cross_scan_width_includes_pose_error():
    pa = ((0.0, 0.0, 0.0), np.diag([0.01, 0.01, 0.001]))
    pb = ((0.0, 0.0, 0.0), np.diag([0.01, 0.01, 0.001]))
    est = width_from_scan_points([2.0, 0.6], [2.0, -0.6], pa, pb)
    assert est.budget["localisation"] > 0.1
    assert est.dominant_source == "localisation"


def test_end_face_visible_removes_one_sided_error():
    inside = width_from_scan_points([0.6, 0.6], [0.6, -0.6])      # close, between the jambs' lines
    outside = width_from_scan_points([2.0, 1.6], [2.0, 0.4])      # robot below both jambs
    assert inside.overestimate_max == pytest.approx(0.0)
    assert outside.overestimate_max > 0.0


def test_far_head_on_view_keeps_one_sided_error():
    """v5.2: from far away the narrow end faces are not sampled although they face the robot."""
    far = width_from_scan_points([2.0, 0.23], [2.0, -0.23])       # 0.46 m door, 2 m head-on
    assert far.overestimate_max > 0.06                            # about one beam spacing per jamb
    near = width_from_scan_points([0.5, 0.23], [0.5, -0.23])
    assert near.overestimate_max < far.overestimate_max


def test_oblique_view_has_larger_overestimate():
    """Hits spread out on a wall seen obliquely: the allowance must grow, not shrink."""
    # end_face_depth=0: no end face counts as seen, so only the wall-face spacing is tested
    head_on = width_from_scan_points([2.0, 0.25], [2.0, -0.25], end_face_depth=0.0)   # ~7 deg off the wall normal
    oblique = width_from_scan_points([0.8, 2.6], [0.8, 2.1], end_face_depth=0.0)      # ~70 deg off the normal
    r_h = np.hypot(2.0, 0.25); r_o = np.hypot(0.8, 2.35)
    assert oblique.overestimate_max / r_o > 1.5 * head_on.overestimate_max / r_h


def test_map_width_bias():
    est = width_from_map(1.15, 0.05)
    assert est.width == pytest.approx(1.20)


def test_decide():
    from markov_loc.measurement import WidthEstimate
    pol = DecisionPolicy(threshold=0.60)
    mk = lambda w, s, o=0.0: WidthEstimate(w, s, {"sensor": s, "edge_sampling": o}, 0.0, o)
    assert decide(mk(0.70, 0.01), pol)[0] == CONFIRMED_SAFE
    assert decide(mk(0.50, 0.01), pol)[0] == CONFIRMED_UNSAFE
    assert decide(mk(0.61, 0.01), pol)[0] == UNCERTAIN
    assert decide(mk(0.63, 0.005, 0.03), pol)[0] == UNCERTAIN     # one-sided error blocks SAFE
    assert decide(mk(0.70, 0.01), pol, loc_status=LOST)[0] == UNVERIFIED


def test_fuse_intersects_one_sided_intervals():
    from markov_loc.measurement import WidthEstimate
    a = WidthEstimate(0.64, 0.01, {"sensor": 0.01, "edge_sampling": 0.04}, 0.0, 0.04)   # [0.60, 0.64]
    b = WidthEstimate(0.62, 0.01, {"sensor": 0.01, "edge_sampling": 0.00}, 0.0, 0.00)   # exact-ish 0.62
    f = fuse([a, b])
    assert f.width == pytest.approx(0.62)
    assert f.overestimate_max == pytest.approx(0.0)
    assert f.sigma < 0.01


def test_fuse_map_is_not_a_bound():
    """Map width (symmetric error) + LiDAR width (one-sided): the map must not win outright."""
    from markov_loc.measurement import WidthEstimate, fuse, width_from_map
    m = width_from_map(0.50, 0.05)                                             # 0.55 +- 0.020
    l = WidthEstimate(0.57, 0.010, {"sensor": 0.010}, 0.0, 0.025)             # [0.545, 0.57]
    f = fuse([m, l])
    assert 0.552 < f.width < 0.565          # between the two, not collapsed to the map value
    assert f.sigma < min(m.sigma, 0.010 + 0.025)
    assert not f.flags


def test_fuse_is_unbiased_for_symmetric_estimates():
    """Averaging noisy symmetric estimates must not pull the result low (old min() did)."""
    from markov_loc.measurement import WidthEstimate, fuse
    rng = np.random.default_rng(1)
    err = [fuse([WidthEstimate(0.56 + rng.normal(0, 0.02), 0.02, {"q": 0.02}),
                 WidthEstimate(0.56 + rng.normal(0, 0.02), 0.02, {"q": 0.02})]).width - 0.56
           for _ in range(400)]
    assert abs(np.mean(err)) < 0.003        # min() would be about -0.011


def test_fuse_single_estimate_unchanged_and_conflict_flagged():
    from markov_loc.measurement import DecisionPolicy, UNCERTAIN, WidthEstimate, decide, fuse
    a = WidthEstimate(0.57, 0.01, {"sensor": 0.01}, 0.0, 0.025)
    assert fuse([a]) is a
    b = WidthEstimate(0.70, 0.01, {"sensor": 0.01}, 0.0, 0.02)
    f = fuse([WidthEstimate(0.55, 0.01, {"q": 0.01}), b])
    assert f.flags and decide(f, DecisionPolicy(0.51))[0] == UNCERTAIN


# ------------------------------------------------------------ localisability
def test_viewpoint_scoring(grid):
    loc = MarkovLocaliser(grid)
    cx, cy = DOORWAY_CENTRE_MAP
    ja, jb = (cx, cy + 0.6), (cx, cy - 0.6)
    res = score_viewpoints(loc, ja, jb, [(1.0, 0.0), (cx, 2.5), (1.0, 1.8)], check_localisation=False)
    by = {(v.x, v.y): v for v in res}
    assert by[(1.0, 0.0)].feasible
    assert not by[(cx, 2.5)].feasible                  # outside the map / not free
    # looking straight through the doorway is better than from the side
    assert by[(1.0, 0.0)].sigma_width < by[(1.0, 1.8)].sigma_width


def test_predicted_pose_uncertainty(grid):
    loc = MarkovLocaliser(grid)
    s = predict_pose_uncertainty(loc, (0.5, 1.0, 0.0))
    assert 0.0 < s.sigma_xy < 0.2


# ------------------------------------------------------------ ROS conversions
def test_ros_conversions(grid):
    q = NS(x=0.0, y=0.0, z=np.sin(0.4), w=np.cos(0.4))
    assert rc.yaw_from_quaternion(q) == pytest.approx(0.8)
    data = np.where(grid.occupied, 100, np.where(grid.free, 0, -1)).reshape(-1)
    msg = NS(info=NS(width=grid.width, height=grid.height, resolution=grid.resolution,
                     origin=NS(position=NS(x=grid.origin[0], y=grid.origin[1]),
                               orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))), data=data.tolist())
    g2 = rc.grid_from_occupancy_msg(msg)
    assert np.array_equal(g2.occupied, grid.occupied) and np.array_equal(g2.free, grid.free)
    scan = NS(ranges=[1.0, float("inf"), 0.01, 2.0], angle_min=-0.1, angle_increment=0.1,
              range_min=0.12, range_max=3.5)
    r, a = rc.scan_arrays(scan)
    assert np.isinf(r[1]) and np.isinf(r[2]) and r[3] == 2.0
    assert a == pytest.approx([-0.1, 0.0, 0.1, 0.2])
    cov = rc.covariance_6x6(np.diag([0.01, 0.02, 0.03]))
    assert cov[0] == 0.01 and cov[7] == 0.02 and cov[35] == 0.03


# ------------------------------------------------------------------ Scene B
def test_scene_b_walls_and_doors():
    from sim.scenes import walls_from_sdf
    w = walls_from_sdf(os.path.join(ROOT, "data", "scene_b", "scene_b_threshold_doors.sdf.xacro"))
    d = {n: (cx, cy, sx, sy) for n, cx, cy, sx, sy in w}
    b1 = (d["divider_before_B2"][1] - d["divider_before_B2"][3] / 2) - (d["divider_before_B1"][1] + d["divider_before_B1"][3] / 2)
    b2 = (d["divider_after_B2"][1] - d["divider_after_B2"][3] / 2) - (d["divider_before_B2"][1] + d["divider_before_B2"][3] / 2)
    assert b1 == pytest.approx(0.46, abs=1e-6) and b2 == pytest.approx(0.56, abs=1e-6)


def test_refinement_beats_grid_resolution():
    from sim.scenes import walls_from_sdf, boxes_in_map, lidar_pose
    g = GridMap.from_yaml(os.path.join(ROOT, "data", "scene_b", "map.yaml"))
    w = walls_from_sdf(os.path.join(ROOT, "data", "scene_b", "scene_b_threshold_doors.sdf.xacro"))
    bx = boxes_in_map(w, (2.015, 0.0275))
    lid = Lidar()
    errs = []
    for k, pose in enumerate([(1.0, 1.25, 0.0), (1.0, -1.25, 0.0), (0.37, 0.61, 0.4)]):
        loc = MarkovLocaliser(g, LocaliserConfig(lidar_x=-0.064))
        loc.reset_gaussian(*pose, 0.15, np.deg2rad(10))
        loc.correct(lid.scan(bx, lidar_pose(pose, -0.064), np.random.default_rng(k)), lid.angles)
        s = summarise(loc)
        errs.append(np.hypot(s.x - pose[0], s.y - pose[1]))
    assert max(errs) < 0.05            # grid cell is 0.10 m


def test_door_window_and_association():
    from markov_loc.measurement import door_search_band, association_check
    assert door_search_band(0.075, 0.10) > door_search_band(0.075, 0.02)
    assert association_check([2.0, 1.0], [2.0, 1.5], door_axis=(0, 1)) == []
    assert association_check([2.0, 1.0], [2.4, 1.1], door_axis=(0, 1)) != []


def test_flagged_measurement_is_uncertain():
    from markov_loc.measurement import WidthEstimate
    est = WidthEstimate(0.70, 0.01, {"sensor": 0.01}, flags=["jamb points not aligned"])
    assert decide(est, DecisionPolicy(threshold=0.51))[0] == UNCERTAIN


# ------------------------------------------------------------ confidence interface
def test_confidence_interpret():
    from markov_loc.confidence import interpret
    assert interpret(None)["level"] == "NO_DATA" and interpret(None)["exit_code"] == 3
    assert interpret({"status": "RELIABLE", "sigma_xy": 0.04, "slam_consistent": True})["exit_code"] == 0
    assert interpret({"status": "RELIABLE", "sigma_xy": 0.04, "slam_consistent": None})["level"] == "OK"
    assert interpret({"status": "DEGRADED", "sigma_xy": 0.2, "slam_consistent": True})["level"] == "CAUTION"
    assert interpret({"status": "AMBIGUOUS", "sigma_xy": 0.05})["level"] == "RELOCALISE"
    assert interpret({"status": "LOST", "sigma_xy": 0.9})["exit_code"] == 2
    assert interpret({"status": "RELIABLE", "sigma_xy": 0.04, "slam_consistent": False,
                      "slam_mahalanobis_sq": 40.0})["level"] == "RELOCALISE"


def test_status_json_roundtrip(grid):
    import json
    from markov_loc.confidence import interpret
    loc = MarkovLocaliser(grid)
    loc.reset_gaussian(0.0, 0.0, 0.0, sigma_xy=0.05)
    s = summarise(loc)
    d = json.loads(rc.status_json(s, True, 1.2, 10.0))
    assert set(["status", "sigma_xy", "slam_consistent", "cov", "stamp"]) <= set(d)
    assert interpret(d)["level"] in ("OK", "CAUTION")


# ---------------------------------------------------------------- v5.3 width checks
def _scan_of_doorway(sensor, half_w=0.23, x0=2.0, t=0.15, step_deg=1.0, offset_deg=0.0):
    """Ray-cast a straight wall x in [x0, x0+t] with an opening |y| < half_w (sensor frame = world)."""
    pts = []
    for a in np.deg2rad(np.arange(-80, 80, step_deg) + offset_deg):
        d = np.array([np.cos(a), np.sin(a)])
        best = None
        if d[0] > 1e-9:                                  # front face x = x0
            s = (x0 - sensor[0]) / d[0]
            y = sensor[1] + s * d[1]
            if abs(y) >= half_w:
                best = s
        if abs(d[1]) > 1e-9:                             # end faces y = +-half_w
            for yf in (half_w, -half_w):
                s = (yf - sensor[1]) / d[1]
                x = sensor[0] + s * d[0]
                if s > 0 and x0 <= x <= x0 + t and (best is None or s < best):
                    best = s
        if best is not None:
            pts.append(np.asarray(sensor) + best * d)
    return np.array(pts) - np.asarray(sensor)


def _jambs(pts, half_w=0.23):
    """Innermost returns on each side of the opening (sensor frame)."""
    up = pts[pts[:, 1] > 0]
    lo = pts[pts[:, 1] < 0]
    return lo[np.argmax(lo[:, 1])], up[np.argmin(up[:, 1])]


def test_end_face_hit_detected_in_scan():
    from markov_loc.measurement import end_face_hits, width_from_scan_points
    pts = _scan_of_doorway((0.6, 0.0))                   # 1.4 m in front, centred: both end faces hit
    a, b = _jambs(pts)
    assert end_face_hits(a, b, pts) == (True, True)
    e = width_from_scan_points(a, b, scan_points=pts)
    assert e.overestimate_max == 0.0 and e.end_face_seen == (True, True)
    assert abs(e.width - 0.46) < 0.01 and not e.flags


def test_front_face_point_keeps_allowance():
    from markov_loc.measurement import end_face_hits, width_from_scan_points
    pts = _scan_of_doorway((0.6, 0.0))
    a, b = _jambs(pts)
    front = pts[(pts[:, 1] > 0.3) & (pts[:, 0] < 1.41)]   # a wall-front point beyond the upper corner
    b_front = front[np.argmin(front[:, 1])]
    hits = end_face_hits(a, b_front, pts)
    assert hits[1] is False
    e = width_from_scan_points(a, b_front, scan_points=pts)
    assert e.overestimate_max > 0.0


def test_wrong_jamb_pair_is_flagged():
    from markov_loc.measurement import width_from_scan_points, decide, DecisionPolicy, UNCERTAIN
    pts = _scan_of_doorway((0.6, 0.0))
    a, b = _jambs(pts)
    wall_up = pts[(pts[:, 1] > 0.35) & (pts[:, 0] < 1.41)]
    b_far = wall_up[np.argmin(np.abs(wall_up[:, 1] - 0.40))]   # 17 cm past the real edge
    a_far = pts[(pts[:, 1] < -0.35) & (pts[:, 0] < 1.41)]
    a_far = a_far[np.argmin(np.abs(a_far[:, 1] + 0.40))]
    # pair with wall returns between them on the wall line
    e = width_from_scan_points(a_far, b_far, scan_points=pts)
    assert e.flags and decide(e, DecisionPolicy(0.51))[0] == UNCERTAIN


def test_sigma_model_added_in_quadrature():
    from markov_loc.measurement import width_from_scan_points, SIGMA_MODEL
    e0 = width_from_scan_points([1.0, -0.3], [1.0, 0.3], sigma_model=0.0)
    e1 = width_from_scan_points([1.0, -0.3], [1.0, 0.3])
    assert abs(e1.sigma ** 2 - e0.sigma ** 2 - SIGMA_MODEL ** 2) < 1e-12
    assert e1.budget["model"] == SIGMA_MODEL


def test_door_axis_projection_removes_depth_error():
    from markov_loc.measurement import width_from_scan_points
    a, b = np.array([1.0, -0.23]), np.array([0.775, 0.23])        # second point 0.225 m nearer
    e0 = width_from_scan_points(a, b, sigma_model=0.0)
    e1 = width_from_scan_points(a, b, sigma_model=0.0, door_axis=(0.0, 1.0))
    assert abs(e0.width - np.hypot(0.225, 0.46)) < 1e-9 and abs(e1.width - 0.46) < 1e-9
