# Group 24 full-system test kit (Scenes A, B, C)

One script runs the whole pipeline in Gazebo: Member 1's exploration goals → SLAM map snapshot →
Member 3's passage detection and map assessment → for every candidate, Nav2 to a viewpoint, Member 2's
localisation checkpoint (`/markov_loc/observe_now`, fresh status), 3 LiDAR scans, width with uncertainty →
decision (selective: reinspect from a new view while UNCERTAIN, max 3 views; single: one view, width ≥ 0.51 m)
→ return home → scored against the ground-truth CSV (used only for scoring).

| File | Role |
|---|---|
| `install_full.sh` (separate file) | unpack to `~/group24_full`, install localiser v5.3 into `~/group24_ws`, check dependencies, run `self_check.py` |
| `run_scene.sh A/B/C` | Terminal 1: Gazebo + SLAM Toolbox + Nav2 (Member 1's worlds, spawn poses, Nav2 params) |
| `start_loc.sh` | Terminal 2: Markov localiser v5.3 |
| `gt_record.py A/B/C` | Terminal 3 (optional): localisation error against Gazebo ground truth |
| `full_test.py A/B/C [--strategy single]` | Terminal 4: the full test |
| `collect_results.py` | one table over all runs (for the 30-run comparison) |
| `inspect_core.py` | the logic without ROS (detection wrapper, viewpoints, jamb selection, decisions, scoring) |
| `member3/` | Member 3's package as delivered (26 Nov) + Member 1's YAML-aware map decoding patch |
| `group24_markov_loc/` | Member 2's localiser v5.3 |

Changes made for integration (please review):
* Member 3's candidates seen only once (count = 1) are kept and inspected; they are marked `support 1`.
  Candidates that are not test passages are listed as "not a test passage" and are not scored.
* Jamb points: Member 1's live rule (returns near the wall line inside a σ-dependent band, split at the largest
  gap near the centre), generalised to any wall direction, innermost point per side. The band is widened by 0.30 m
  for restricted clearances, because an obstacle's face may stand in front of the wall line (C1). The width is measured
  along the opening (`door_axis`), and the alignment check is skipped for restricted clearances.
* Views whose estimate fails a check (flags) are kept in the log but not fused.

Offline check of the logic with the real 23 Nov Gazebo scans (recorded poses used in place of navigation):
Scene C 5/5 test passages found and correctly decided (widths within 1.2 cm), plus 4 extra candidates (narrow gaps
between obstacles). Scene B: B2 correct; B1 had no recorded scans near a viewpoint. Scene A: the detector finds A1 on
the saved map. The ROS part has not been run here: please send the first run's output.
