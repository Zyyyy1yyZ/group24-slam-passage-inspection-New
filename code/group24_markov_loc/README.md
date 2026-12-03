# Group 24 – Member 2: Markov localisation with uncertainty for reinspection

Hand-written discrete (grid) Markov localiser (Lecture 3; Fox, Burgard & Thrun 1999)
running beside SLAM Toolbox. This is the algorithm we program ourselves, which the
course requires. It also produces the uncertainty information that the proposal
feedback asked for, so that reinspection can depend on how reliable a width
estimate is, not only on how close it is to the threshold.

Everything except `markov_loc/ros_node.py` is plain numpy/scipy and runs without ROS.

```
markov_loc/
  grid_map.py          occupancy grid (from map_saver yaml/pgm or a nav_msgs/OccupancyGrid)
  localiser.py         belief grid, odometry motion model, likelihood-field sensor model,
                       Bayes correction + normalisation, recovery, tracking window
  uncertainty.py       belief -> pose, 3x3 covariance, entropy, modes, status, SLAM cross-check
  measurement.py       width uncertainty budget, one-sided edge error, fusion, decide()
  localisability.py    predicted localisation quality at a pose; reinspection viewpoint ranking
  ros_conversions.py   message <-> numpy helpers (unit tested without ROS)
  confidence.py        status -> OK / CAUTION / RELOCALISE / NO_DATA (shared rules for scripts)
  consistency.py       SLAM guard: no RELIABLE while inconsistent with SLAM; re-anchor after 3 updates
  ros_node.py          ROS 2 Jazzy node
tools/                 replay_bag.py (localiser replay of a Gazebo rosbag), gazebo_gt/ (ground-truth test kit),
                       passage_replay/ (real scans through Member 3's passage pipeline)
scripts/               loc_confidence.py (bash/Python check of /markov_loc/status), install_scripts.sh
sim/                   2-D simulator (true walls from Member 1's SDF worlds) + experiments:
                       run_experiments.py (Scene A), run_scene_b.py (Scene B observation run),
                       run_scenes_bc.py (Member 1's autonomous runs, Scenes B and C), scenes.py (any SDF world)
test/                  37 unit tests:  python -m pytest test -q
data/                  Member 1's SLAM maps and world files (Scene A; data/scene_b/ for Scene B)
results/               figures + summary.json (Scene A); results/scene_b/ (Scene B)
config/, launch/       ROS parameters and launch file
```

## 1. The algorithm

| Step | Implementation |
|---|---|
| Belief | 3-D histogram over (θ, y, x): 0.10 m cells (2 × the 0.05 m SLAM map), 72 heading bins (5°). Only free cells with ≥ 0.08 m clearance from walls. |
| Prediction | Odometry motion model (rot1, trans, rot2), Thrun Table 5.5/5.6. Each heading layer is shifted along its own direction, headings rotated, then Gaussian noise whose size grows with the motion (α1–α4). |
| Sensor model | Likelihood field: distance transform of the map → per-endpoint Gaussian + random term; 60 of 360 beams per update; computed as strided array slices, so a full update takes about 28 ms. |
| Correction | log-space Bayes rule, normalisation, tempered likelihood (weight 0.25, chosen by calibration in E0, because neighbouring beams are not independent). |
| Sub-cell refinement | The belief grid is 0.10 m / 5°. After each correction, a small continuous scan-matching search (bilinear lookup in the likelihood field, 1 cm / 0.25° steps) around the belief peak gives the reported pose. It is used only when the belief is already tight and at least a third of the beams return; otherwise the belief mean is reported. The covariance stays the belief's, so σ is conservative. |
| Recovery | Augmented-MCL idea (short- vs long-term scan fit): a small drop first widens the belief locally; a sustained drop injects uniform mass (global). |
| Tracking window | While tracking, the belief is kept within 1.5 m of its peak. Scene A is point-symmetric about the doorway, so without this a "twin" pose in the other room slowly gathers mass (we observed this). Global mode is used after `reset_uniform()` or a global recovery, until the belief has converged. |
| Active region | While tracking, prediction and the scan likelihood are computed only inside the window plus a motion margin (Scene C map: 102 → 61 ms per update, identical results). |

## 2. What it outputs (interface for Members 1 and 3)

`/markov_loc/pose` – `PoseWithCovarianceStamped` in `map` (3×3 x, y, yaw covariance filled in).

`/markov_loc/status` – `std_msgs/String` containing JSON:

```json
{"status": "RELIABLE", "x": 1.998, "y": -0.024, "theta": -0.044,
 "sigma_xy": 0.066, "sigma_theta_deg": 1.9, "cov": [[...]], "entropy": 0.03,
 "n_modes": 1, "main_mode_mass": 1.0, "modes": [[2.0, -0.02, 1.0]],
 "scan_fit": 0.68, "fit_ratio": 1.05, "recovery": "none",
 "slam_consistent": true, "slam_mahalanobis_sq": 0.8, "stamp": 1234.5}
```

| status | meaning | suggested action (state machine, Member 1/3) |
|---|---|---|
| `RELIABLE` | one tight hypothesis (σ ≤ 0.10 m, ≤ 5°), scans fit the map as usual | measure passages now |
| `DEGRADED` | one hypothesis but wide, or scans fit the map clearly worse than usual | measure, but add the pose error (`measurement.py`); good moment to rescan |
| `AMBIGUOUS` | ≥ 2 far-apart hypotheses (e.g. the symmetric twin) | do not attach measurements to the map; move to a distinctive spot |
| `LOST` | belief spread out | stop; if still LOST after a rescan → report failure (as in the proposal) |
| `slam_consistent: false` | SLAM pose outside the 99 % region of our belief | one of the two is wrong: rescan; if it persists → failure / `reinitialise` service |

`/markov_loc/belief` – xy marginal as an `OccupancyGrid` for RViz.

The filter updates only when the robot moves (every 0.10 m or 10°). **The last status is re-published every second**, so a stationary robot (e.g. at an observation point) still has a current status to read.
v5.3: the status topic is **latched** (QoS `TRANSIENT_LOCAL`, depth 1). Subscribe with the same QoS and the latest status
arrives at once, with no wait for the next re-publish (`scripts/loc_confidence.py` does this). Plain subscribers still work.

Services: `/markov_loc/reinitialise` (around the SLAM pose), `/markov_loc/global_localisation`, and (v5.3)
`/markov_loc/observe_now`. The last one is written by Member 1 during integration: at an observation checkpoint it runs one
normal predict + correct on the newest scan, even below the movement threshold, and never corrects the same scan twice.
It refuses a stale scan (age outside −0.25…2 s) or a scan without odometry within 1 s. The reply message is JSON:
`scan_stamp`, `update_performed`, `already_processed`, `update_count`.

**Library for Member 3** (`from markov_loc.measurement import ...`):

* `width_from_scan_points(p_a, p_b, pose_a, pose_b)` → `WidthEstimate` with `sigma`, `overestimate_max`
  and a budget split into `sensor`, `edge_sampling` and `localisation`. If both jamb points
  come from the same scan, the pose error cancels. If they come from two scans, the two
  pose covariances are added. `overestimate_max` is the one-sided allowance: one hit spacing per jamb,
  larger for oblique views, and zero only for a jamb whose end face is seen. **v5.3: pass `scan_points=` (all
  returns of the same scan, robot frame)**. The function then checks in the scan whether each jamb point lies on
  the end face (`end_face_hits`), instead of predicting it from geometry. It also flags the pair if returns lie on
  the wall line inside the measured opening (`returns_inside_opening`): the points are then not the opening edges.
  Every estimate now includes a calibrated model error `sigma_model = 0.005 m`. Optional `door_axis=` (unit vector
  along the opening, same frame): the width is then measured along the opening, not as a straight line. This removes
  the over-estimate when the two points lie at different depths (Scene C, C1: a wall end and an obstacle corner 0.225 m
  in front of it gave 0.50 m for 0.46 m). See section 5d.
* `width_from_map(width, resolution)` → removes the −1 cell bias (Scene A: map 1.15 m vs true 1.20 m).
* `fuse([...])` → combines estimates of one passage (several viewpoints, or a map width with a LiDAR width).
  The likelihoods are multiplied on a fine width grid: symmetric errors average out, while the LiDAR's
  one-sided over-estimate is cut by whichever estimate bounds it best. Estimates that contradict each other
  (> 3σ) are flagged, so `decide()` asks for a reinspection. (v5.1; v5 took the minimum width, which treated a map
  width as a bound and pulled results about 0.6 cm low. Yara spotted this. See E7.)
* `decide(est, DecisionPolicy(threshold), loc_status)` → `CONFIRMED_SAFE` / `CONFIRMED_UNSAFE` /
  `UNCERTAIN` (→ reinspect) / `UNVERIFIED_LOCALISATION`. The policy is asymmetric
  (k_safe = 2 > k_unsafe = 1) because a false SAFE can cause a collision, while a false UNSAFE only costs a detour.
* `door_search_band(wall_half_thickness, pose_sigma)` → how far from the door line LiDAR points may be
  attributed to the door. **It must grow with the localisation σ** (Scene B: with a fixed window, a few cm of pose
  error made a 0.46 m door measure up to 0.74 m, i.e. a false SAFE).
* `association_check(p_a, p_b, door_axis)` → flags jamb points that are not lined up across the opening;
  a flagged `WidthEstimate` makes `decide()` return `UNCERTAIN`.
* `localisability.score_viewpoints(loc, jamb_a, jamb_b, candidates, previous_viewpoint)` →
  ranks reinspection viewpoints by predicted width error and localisation quality. It excludes
  points that are not free, are too close to walls, cannot see a jamb, or repeat the previous view.

## 3. How this answers the proposal feedback

| Feedback | Our response |
|---|---|
| Reinspection should depend on how reliable the estimate is, not only on how close it is to a fixed threshold | `decide()` uses the width **and** its uncertainty; the uncertainty includes the localisation covariance at measurement time and the status gate. |
| Do not treat the width as exact; map resolution, LiDAR noise, localisation and viewpoint all matter | Explicit budget: map quantisation (±½ cell per edge, −1 cell bias), range noise, **one-sided edge-sampling error** (the nearest beam is always beyond the corner, so the raw width can only be too large), and localisation error when points come from different poses. |
| A second scan from the same pose repeats the same errors; choose a different, safe, reachable viewpoint | E6a shows exactly this: from a fixed pose the scan-to-scan spread is 5 mm, while the viewpoint-dependent overestimate reaches 25 mm (worst 10 %). `score_viewpoints` prefers views where both jamb end faces are visible and where localisation is good (E5 map). |
| Distinguish a passage that really is too narrow from one that only looks narrow because of uncertainty | `CONFIRMED_UNSAFE` only when even the optimistic bound is below the threshold. Otherwise `UNCERTAIN` names the dominant error source. Measurements taken while `AMBIGUOUS`/`LOST` are `UNVERIFIED_LOCALISATION`. |
| Report false SAFE and false UNSAFE separately | E6b does this, together with the cost in rescans and extra travel. |

## 4. Validation (offline, Scene A)

The simulator ray-casts the **true walls from Member 1's SDF**, while the filter uses the
**real SLAM map** (`map.pgm`). So map errors such as one-cell-thick walls and the
missing south-wall cells are part of the test.
The map frame is world + (2.025 m, 0.02 m), found by scan matching. Reproduce with:
`python -m sim.run_experiments` (about 10 min); numbers are written to `results/summary.json`.

| Exp. | Question | Result |
|---|---|---|
| E0 | Which likelihood weight gives an honest σ? | With sub-cell refinement the error (1.1 cm) is far below σ (3.8–5.2 cm) for every weight tried: 100 % within 2σ, so σ is **conservative** (set by the 0.10 m grid). Weight 0.25 kept. |
| E1 | Tracking accuracy (5 runs, odometry with 3 % scale error, 3°/m drift) | RMSE **1.1 cm** (3.9 cm before refinement), p95 1.8 cm, heading RMSE 0.16°; odometry alone drifts to 15 cm (max 42 cm); 100 % within 2σ; **42 ms/update** (p95 56 ms) |
| E2 | Global localisation from a uniform prior | first scan gives two mirror-image hypotheses (true + twin, 53 % / 47 %) → reported **AMBIGUOUS**; resolved at the next update from small map asymmetries |
| E3 | Kidnapped robot | 1.2 m: recovered in 1 update. Carried into the other (congruent) room: the filter locks onto the look-alike pose with a small σ, which no single-belief method can notice. The **SLAM cross-check flags it immediately** (inconsistent in 100 % of later updates) |
| E4 | Does σ follow the true error? (6 conditions × 3 runs) | rank correlation across conditions ρ = 0.77; 99 % within 2σ; **91 %** of updates with error > 0.15 m are flagged non-RELIABLE (the rest have σ ≈ 0.07–0.10 m, i.e. error within about 2σ); 11 % false alarms, all in the short-range conditions |
| E5 | Where can the robot localise well from one scan? | weak spots: the centre of each room and the doorway itself (σ up to 0.2 m); elsewhere about 0.05 m. 98 % of cells have a twin, so global relocalisation from one scan is impossible in Scene A and tracking is required |
| E6a | Width error vs viewpoint (true pose, 12 scans × 156 viewpoints) | median error 1.1 cm, worst 10 % 2.6 cm, mostly **overestimates**; repeat scans barely change it (σ 5 mm). v5.2: the reported interval covers the truth **96 %** of the time (v5.1: 92 %), at the price of a larger allowance (median 7.3 cm vs 1.3 cm) and a weaker ranking of viewpoints by predicted error (ρ = 0.23 vs 0.56) |
| E6b | Decision demo, threshold 0.60 m (illustrative, for Member 3) | for a 0.58 m doorway a single scan says SAFE in **32 %** of trials vs **0 %** with uncertainty-aware reinspection (v5.1: 1.5 %; rescan in 46 % of trials). The cost of v5.2 is caution 2 cm above the threshold: a 0.62 m doorway stays unresolved after 3 attempts in 63 % of trials (counted as false UNSAFE; v5.1: 3.5 %). At ±0.05 m no errors |
| E7 | Fusing a map width with one LiDAR width, threshold 0.51 m (300 trials × 4 widths; map at a random grid phase) | No false SAFE with any method. The v5 fuse (min) made **32 % false UNSAFE** for a safe 0.53 m door; the v5.1 fuse makes **0 %** and sends doubtful cases to reinspection (72 % at 0.53 m with the v5.2 allowance, 33 % with the v5.1 one). Map width alone needs a reinspection 23–100 % of the time near the threshold. |

### Limitations (worth stating in the report)
* The numbers in this section come from a 2-D simulator driven against Member 1's real SLAM maps. Gazebo
  ground-truth runs (section 5b) give 3–4 cm instead of 1–2 cm, and exposed a failure mode during exploration
  (fixed in v5 and confirmed live).
* After sub-cell refinement the reported σ (about 4 cm) is larger than the typical error (1–2 cm). It is
  conservative because it comes from the 0.10 m belief grid. That is safe for decisions, but it may cause some
  unnecessary rescans when widths are fused across scans.
* Scene A is symmetric. If the localiser ever locks onto the other room, its own σ cannot
  reveal it; detection relies on the SLAM cross-check. If possible, add an asymmetric feature
  to Scenes B and C.
* The localiser uses the same scans that SLAM used to build the map, so the two are not fully
  independent. The cross-check catches gross failures, not small shared biases.
* E6 uses a simple reference width estimator. Member 3's estimator should be plugged into the
  same `WidthEstimate` / `decide()` interface.

## 4b. Scene B validation (Member 1's threshold doors, observation_02 run)

Scene B: divider at world x = 0 with **B1 0.46 m (unsafe)** and **B2 0.56 m (safe)**, threshold **0.51 m**
(TurtleBot3 Waffle 0.31 m + 2 × 0.10 m; Waffle LiDAR 6.4 cm behind `base_link`). Member 1's route: start →
B1 observation (1.0, −1.25) → B2 observation (1.0, 1.25) → start, then B2 crossing to (2.8, 1.25) and back
(all Nav2 goals succeeded). Reproduce with `python -m sim.run_scene_b` (about 3 min); numbers in
`results/scene_b/scene_b_summary.json`.

| Part | Question | Result |
|---|---|---|
| map frame | How does Member 1's map relate to the world? | map = world + (2.015, 0.028) m near the start (scan-matched). **The final map draws room 2 shifted by about 5.7 cm** (−5.5, +1.5 cm) relative to room 1: SLAM drift after the crossing. |
| SB1 | Localisation along the real route (5 runs each, real SLAM maps) | Route 1: RMSE **2.2 cm**, max 3.2 cm, 100 % within 2σ, error at B1/B2 observation points about 2 cm, always RELIABLE. Route 2: RMSE 5.0 cm overall; in room 2 it is 9.0 cm vs the world but **4.6 cm vs the map-consistent truth**: the filter follows the (shifted) map, as it should. About 40 ms/update. |
| SB2 | Is Scene B as ambiguous as Scene A? | Less so: the true pose beats its 180° "twin" by 9–13 log-likelihood units per scan (door widths/positions differ). From a uniform prior it is RELIABLE and correct after 3 updates, never confidently wrong. |
| SB3a | Widths read from the SLAM maps | B1: 0.40 m in both maps (true 0.46). **B2: 0.55 m in map.yaml but 0.50 m in map_after_B2_crossing.yaml** (true 0.56). A naive "map width ≥ 0.51" rule therefore calls B2 **unsafe after the crossing (false UNSAFE)**. With bias correction and uncertainty: B1 → CONFIRMED_UNSAFE in both maps; B2 → CONFIRMED_SAFE (first map) and **UNCERTAIN → reinspect** (final map). |
| SB3b | LiDAR widths at the observation points (300 stops spread over the Nav2 goal tolerance 0.25 m / 0.25 rad, pose error σ 4 cm or 10 cm) | With a **fixed** door window: 5/294 (σ 4 cm) and 2/246 (σ 10 cm) **false SAFE for B1** (widths up to 0.74 m), plus missed measurements. With the **localisation-aware window + association check**: 0 errors out of 1200 measurements, widths B1 0.45–0.48 m, B2 0.55–0.58 m. v5.2: B1 still confirmed UNSAFE on the first scan; B2 (5 cm above the threshold) now needs one rescan at 26–33 % of the stops (v5.1: none), because the end faces are not sampled from Member 1's point 1.0 m in front. |
| SB4 | Are Member 1's observation points good viewpoints? | v5.1 said yes (rank 22/132 and 27/169). With the v5.2 allowance they rank 37 and 40: at 1.0 m in front the end faces are too sparsely sampled (predicted error 4 cm). The best points are about 0.6 m in front of the door (predicted error 0.5 cm). **Recommendation: measure near-threshold doors from about 0.6 m.** |

**What Scene B shows**

1. Localisation is good enough for the doors (about 2 cm at the observation points). Its main influence
   on the width is which LiDAR points get attributed to the door, not the distance between them. That is why
   the search window must use the localisation σ.
2. Widths read from the map are not stable near the threshold: the same door B2 was 0.55 m and then 0.50 m
   after more mapping. Uncertainty-aware classification turns that into "reinspect" instead of a wrong answer.
3. SLAM map distortion (room 2 shifted about 5.7 cm) is a map error that every map-frame estimate
   inherits. It is invisible to the robot and only shows up against ground truth.

## 4c. Member 1's autonomous runs (Scene B run 01, Scene C run 2026-11-23)

Reproduce with `python -m sim.run_scenes_bc` (about 7 min); numbers in `results/scenes_bc/scenes_bc_summary.json`.
The route is rebuilt from Member 1's goal log (12 + return goals in B, 38 + return in C), with the goals joined by A*
paths on the final map (robot radius 0.22 m, as in Nav2). The localiser runs along it against the true walls
(3 runs, noisy odometry, Waffle LiDAR offset).

| | Scene B (15 m route) | Scene C (120 m route, 4 rooms + L corridor + obstacles) |
|---|---|---|
| map = world + | (2.033, 0.033) m | (4.015, 3.040) m |
| position RMSE / max | 4.3 cm / 7.3 cm | **2.2 cm** / 15.9 cm (one update) |
| odometry alone, max error | 0.44 m | **1.47 m** |
| within reported 2σ | 93 % | 99.96 % |
| status | 100 % RELIABLE | 99.9 % RELIABLE (4 DEGRADED updates) |
| time per update | 41 ms | 61 ms |

Passages read off the final maps (`width_in_map`: narrowest run of non-occupied cells), threshold 0.51 m:

| Passage | True | Map raw | Naive (raw ≥ 0.51) | Corrected ± σ | Uncertainty-aware |
|---|---|---|---|---|---|
| B1 | 0.46 unsafe | 0.40 | unsafe ✓ | 0.45 ± 0.02 | CONFIRMED_UNSAFE ✓ |
| B2 | 0.56 safe | 0.50 | **unsafe ✗** | 0.55 ± 0.02 | **UNCERTAIN → reinspect** |
| C1 | 0.46 unsafe | 0.40 | unsafe ✓ | 0.45 ± 0.02 | CONFIRMED_UNSAFE ✓ |
| C2 | 1.20 safe | 1.15 | safe ✓ | 1.20 ± 0.02 | CONFIRMED_SAFE ✓ |
| C3 | 0.90 safe | 0.85 | safe ✓ | 0.90 ± 0.02 | CONFIRMED_SAFE ✓ |
| C4 | 0.70 safe | 0.65 | safe ✓ | 0.70 ± 0.02 | CONFIRMED_SAFE ✓ |
| C5 | 0.56 safe | 0.50 | **unsafe ✗** | 0.55 ± 0.02 | **UNCERTAIN → reinspect** |

Every map width is exactly one cell (5 cm) below the truth. These values match Member 3's measurements.
The two safe doors 5 cm above the threshold (B2, C5) are false UNSAFE for a naive rule, and get a rescan with
the uncertainty-aware rule. The reconstructed routes cross B2, C2, C3, C4 and C5 but never the unsafe B1 or C1.
That is because the maps draw them 0.40 m wide, narrower than the robot (0.44 m), not because of any explicit
safety rule.

## 5. Running in ROS 2 (Jazzy)

```bash
cp -r group24_markov_loc ~/group24_ws/src/
cd ~/group24_ws && colcon build --packages-select group24_markov_loc && source install/setup.bash
ros2 launch group24_markov_loc markov_loc.launch.py          # use_sim_time:=true by default
ros2 topic echo /markov_loc/status
```
**Live check (17 Nov 2026, ROS 2 Jazzy + Gazebo Harmonic in WSL, TurtleBot3 Burger in `turtlebot3_world`, SLAM Toolbox):**
the node found `/map`, `/odom`, `/scan` and the LiDAR frame `base_scan` automatically, initialised from the SLAM pose and
published 65 updates in 60 s while the robot was teleoperated: all `RELIABLE`, σ 2.9–5.9 cm, all consistent with
SLAM (Mahalanobis² about 1.5, threshold 11.34), 23–28 ms per update. This was a short drive in the standard TurtleBot3 world;
`run_check_v2.sh` reproduces the check.

## 5b. Gazebo ground-truth runs in the team's scenes (23 Nov 2026)

Setup: Member 1's worlds, spawn poses and Nav2 parameters (`tools/gazebo_gt/run_scene.sh`), Waffle, SLAM Toolbox,
Nav2 driving through Member 1's successful exploration goals (`tour.py`). Ground truth = Gazebo's own model pose
(`gz topic -e -t /world/default/dynamic_pose/info`), aligned to the SLAM map frame at the start
(`gt_record.py`). The Scene C run was also recorded as a rosbag and replayed offline (`tools/replay_bag.py`).

| run | path | Markov error vs ground truth | SLAM error | status |
|---|---|---|---|---|
| Scene B, all 13 goals, v4 live | 14.7 m | mean 6.1 cm, RMSE 6.4 cm, max 11.1 cm, heading 0.9° | mean 1.1 cm | 150/150 RELIABLE |
| Scene C, first 12 goals, v4 live | 32 m | **jump at 22 s to a 180°-flipped pose 1.4 m back; 95 s wrong (max 8.8 m) while reporting RELIABLE, σ 5 cm** | mean 4.1 cm | SLAM check flagged 178/179 large-error updates |
| Scene C, same data replayed with v5 | 32 m | RMSE 5.5 cm, max 14.6 cm, heading 0.4°, 100 % within 2σ | mean 4.1 cm | 266 RELIABLE, 13 DEGRADED, 0 false RELIABLE |
| **Scene B, all 13 goals, v5 live** | 14.8 m | mean 3.9 cm, **RMSE 4.3 cm**, max 11.9 cm, heading 0.14°, 99.3 % in 95 % ellipse | mean 1.0 cm | 147 RELIABLE, 1 DEGRADED |
| **Scene C, all 39 goals, v5 live** | **128.5 m** | mean 2.7 cm, **RMSE 3.0 cm**, max 12.4 cm, heading 0.23°, **100 %** in 95 % ellipse, 0 updates > 15 cm | mean 2.7 cm | 1061 RELIABLE, 41 DEGRADED |

In both v5 live runs the estimate stayed consistent with SLAM at every update, so the SLAM re-anchor never fired:
the improvement comes from the filter itself (fixes 1 and 2), not from borrowing the SLAM pose.

**Cause of the Scene C failure (found by replaying the bag).** No recovery fired. During exploration the space
ahead of the robot was still unknown, and endpoints in unknown cells scored only 25 % of a wall hit. The flipped pose
looks back into the mapped start room, so its scan fitted the partial map better than the true pose looking into the
unknown corridor; the 1.5 m tracking window followed the posterior peak, so it did not stop the jump.

**Fixes in v5** (each one alone removes the jump on the replay; together they are defence in depth):

1. *Frontier-aware unknown space*: unknown cells connected to mapped free space (open frontiers) are nearly neutral
   (`p_unknown_hit = 0.9`); unknown space sealed off by walls and outside the map keeps the old 0.25
   (`p_unknown_finished_map`). A plain 0.9 everywhere broke global localisation in Scene A (E2) and the unmapped-box
   test (E4 RMSE 1 cm → 51 cm), the frontier-aware version does not.
2. *Tracking gate on the predicted pose*: while tracking, the window is centred on the prior, not the posterior, and
   heading may not jump by more than `heading_window = 60°` in one update.
3. *SLAM guard* (`markov_loc/consistency.py`, ROS node): a SLAM-inconsistent estimate is never published as RELIABLE,
   and after 3 inconsistent updates in a row the belief is re-initialised around the SLAM pose (logged as
   `slam_reanchor`, parameter `slam_reanchor_after`, 0 = off).

Regression after the change: E1 tracking RMSE 1.1 → 1.0 cm, E2 global localisation unchanged (correct mode, 1 cm),
E3 kidnap recovery same or faster, E4 confidence table identical; all 27 unit tests pass.

**Confirmed live (v5, 23 Nov).** Over 143 m of driving in Scenes B and C the error never exceeded 12.4 cm, the reported
uncertainty covered the true error (99.3 % / 100 %), and the Scene C failure did not recur. Gazebo accuracy (3–4 cm)
is still worse than the offline simulator (1–2 cm); in Scene C it matches the SLAM map's own error (2.7 cm), which the
localiser inherits because it localises against that map. Figures: `results/gazebo/scene_c_v4_vs_v5.png`,
`sceneB_v5_live_plot.png`, `sceneC_v5_live_plot.png`; raw data and rosbags are kept by Member 2.


## 5c. Real Gazebo scans through the passage pipeline (26 Nov 2026, v5.2)

`tools/passage_replay/` replays the 23 Nov v5 rosbags through Member 3's pipeline: the final SLAM map → passage
detection, then every scan 0.4–2.5 m from a passage → `reassess_from_scan()` with the Markov pose and status of
that moment, checked against the ground-truth CSVs (Scene B 886 scans, Scene C 4 970 scans).

| Door (true) | Scans | v5.1 confirmed SAFE / UNSAFE | **v5.2** confirmed SAFE / UNSAFE | v5.2 wrong |
|---|---|---|---|---|
| B1 0.46 unsafe | 262 | **15** / 20 | **0** / 23 | 0 |
| B2 0.56 safe | 264 | 120 / 0 | 124 / 0 | 0 |
| C1 0.46 unsafe | 360 | 0 / 50 | 0 / 59 | 0 |
| C2–C5 safe | 1 876 | 882 / 0 | 919 / 0 | 0 |

**The bug (found here).** The 15 false SAFE for B1 all came from 2.1–2.4 m oblique views. The width came out
about 0.54 m, but v5.1 allowed no over-estimate: it accepted a jamb's end face as "seen" whenever the robot was on
the side it faces, however far away, and it scaled the wall-face spacing by cos(incidence) instead of dividing by it.
**Fix (v5.2, `width_from_scan_points`)**: an end face counts as seen only if the hit spacing along it is at most
`end_face_depth/2` (default 0.10 m, so at least two hits on a 0.10 m face); otherwise the allowance is one hit spacing
along the wall, r·Δθ/max(|cos|, 0.5). On the real scans this removes every false SAFE, while the number of SAFE
confirmations stays the same or rises. In the offline Scene A demos it is more cautious (E6b, SB3b, SB4 above). 32 unit tests pass.

The same replay showed that Member 3's "seen at least twice" filter misses B1 and C4 on these live maps (each found
only once); this is reported to Member 3.

## 5d. v5.3 – checked against the 26 Nov integration runs (Member 1)

Member 1 ran the full B/C pipeline in Gazebo on 26 Nov (localiser v5) and saved the raw scans: 13 views, 39 frames,
B1, B2 and C1–C5, from 0.9 to 3.4 m. All 11 final decisions were correct and widths were within ±10 mm of the design
values. Replaying those frames showed three things in the width model:

| Finding | Effect | v5.3 change |
|---|---|---|
| The reported σ (2–6 mm) was too small: errors reach 10 mm, and 3 of 39 frames fall outside the 2σ interval | the interval was not honest; Member 1 noted it in his review | `sigma_model = 0.005 m` added in quadrature (corner shape, simulated sensor, jamb choice). With it, 39/39 frames are covered; 0.003 m was the smallest value that covered all, and 0.005 m leaves a margin |
| The v5.2 geometric end-face rule gave 15–65 mm allowances to points that **were** on the end face. In the map they lie about 8 cm behind the wall front. B2 seen from 1.4 m then became UNCERTAIN | With v5.2, 4 of Member 1's 6 B2 frames from 1.4 m became UNCERTAIN although they were within 8 mm. The wider doors only passed because their margin is large | `end_face_hits()` decides from the scan itself, with no pose. It fits the wall front from the returns beyond each jamb. A jamb point 3–20 cm behind that front is on the end face (allowance 0); otherwise the allowance stays. The v5.2 rule is the fallback when the wall is not seen |
| Without the allowance, a wrong jamb pair would pass unchecked | in the 23 Nov Scene B bag, a 2.2 m view of B1 gave 0.57 m (true 0.46) with two wall returns *inside* the "opening" → false SAFE | `returns_inside_opening()` flags any return on the wall line between the two jamb points → `decide()` returns UNCERTAIN |

**Results.** These use the same replays as before, with the same point selection and fusion, and the scan points passed in.

* Member 1's 39 live frames: 0 wrong (23 SAFE, 12 UNSAFE,
  4 UNCERTAIN, all from views ≥ 3 m or with neither end face seen). 2σ coverage of the design width: 90 % as run (v5), 100 % with v5.3. Median allowance: v5.2 rule 49 mm, v5.3 0 mm.
* 23 Nov Scene B/C bags through Member 3's extraction (1 135 frames, 0.3–2.5 m): **0 wrong** for v5.2 and for v5.3.
  The inside-opening check fires on 300 frames. Their width error has a median of +65–81 mm (other frames: +8–15 mm), so these are
  real selection errors by `extract_boundary_points` (reported to Member 3). They are now UNCERTAIN instead of relying
  on the allowance being large enough.
* Offline Scene A (E6/E7 re-run, true pose): interval coverage 96 % → 98 %, median allowance 7.3 → 3.7 cm.
  Near-threshold caution stays. In E6b, a 0.62 m door (threshold 0.60) is unresolved after 3 attempts in 71 % of trials
  (v5.2: 63 %), and there is 0 false SAFE at every width. E7 is unchanged in kind (0 false SAFE, 0 false UNSAFE for the new fuse).
* SB4's advice "measure from 0.6 m" was based on the v5.2 geometric rule. With `scan_points` the end faces seen from
  Member 1's 1.0–1.4 m points are recognised, so those points are fine.

ROS node: `/markov_loc/observe_now` (Member 1's patch, merged unchanged) and the latched status topic. 37 unit tests pass.
`tools/integration_check/check_live_frames.py EVIDENCE_DIR PACKAGE_DIR` repeats the 39-frame check.

## 6. Confidence check for scripts (`scripts/loc_confidence.py`)

Install into the folder the exploration scripts use: `bash scripts/install_scripts.sh` → `~/group24_ws/scripts/loc_confidence.py`.

```bash
python3 ~/group24_ws/scripts/loc_confidence.py            # latest status (waits <= 5 s)
case $? in
  0) echo "OK: measure / continue" ;;
  1) echo "CAUTION: continue; rescan before a near-threshold measurement" ;;
  2) ros2 action send_goal /spin nav2_msgs/action/Spin "{target_yaw: 6.283}"     # rescan
     python3 ~/group24_ws/scripts/loc_confidence.py --wait-ok 15 || echo "localisation failure: stop and report" ;;
  3) echo "no localisation status: is markov_localiser running?" ;;
esac
```

Printed line, e.g. `LOC OK status=RELIABLE sigma_xy=0.063 slam_consistent=True | localisation RELIABLE -> continue / measure`.
From Python: `from loc_confidence import read_status; status, verdict = read_status(timeout=5)`. The rules are in
`markov_loc/confidence.py` (`interpret()`), so the shell and Python paths behave identically.
