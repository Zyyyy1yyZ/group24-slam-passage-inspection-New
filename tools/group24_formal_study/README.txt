Group 24 formal repeated comparison runner, 28 November 2026

After stopping the old localisation terminal and the old simulation terminal:
    bash ~/group24_formal_study/run.sh

Each invocation runs ONE scheduled fresh trial and then stops the simulation,
localiser and recorder processes it started. The first slot is F01, A, single,
repetition 1. There are 30 slots: scenes A/B/C, two strategies, five repetitions
each. Within a scene, single/selective order alternates between repetition pairs.
No old reproduction or supplementary-probe record is relabelled as formal data.
Status only: bash ~/group24_formal_study/run.sh --status
Export all recorded trials: bash ~/group24_formal_study/run.sh --export-all

The peer kit is copied once into a separate, timestamped formal campaign, with
all original file hashes frozen. Current installed v5.3 localiser modules, launch
and config must match the snapshot. The original workspace, peer reproduction
results, helper configuration and .bashrc are not modified.

Controls fixed for this campaign:
- Same original supplied worlds, spawn poses, navigation configs and waypoints.
- Every attempt starts a fresh Gazebo, SLAM map and localiser. No skip-explore,
  warm map, extra pretrial spin, far-first-view profile or threshold/noise change.
- Two fixed pretrial observation checkpoints: after ROS readiness and after the
  Gazebo GT recorder is started. OK/CAUTION is allowed only with SLAM consistency.
- Peer single: one pose, median of three scans, width >= 0.51m => SAFE. It retains
  common localisation checks and extraction; final decision ignores uncertainty.
  Original single code also computes a counterfactual selective verdict for
  logging; the measured elapsed time includes that shared computation.
- Peer selective: unchanged map + accepted-LiDAR uncertainty rule and up to three
  same-side views. The peer guard constrains requested positions; actual pose
  separations are retained for subsequent audit, not assumed valid from goals.
- Common 1800-second test-process wall-time cap. Navigation recoveries and failed
  or unresolved outcomes remain in reporting. No retries to select a better result.
- No explicit random seed set; these are fresh-session repetitions, not a claim
  of prespecified independently randomized sensor-noise seeds.

Ground-truth recording starts before trial motion and must align before the test
starts. It uses Member 2's unmodified Gazebo recorder with initial world-to-SLAM
alignment. Raw trajectories and full recorder summaries remain available. Runner
RMSE uses pose-update samples within the test-process interval only; it is not a
time-weighted or ground-truth-complete coverage metric. If recording later fails,
the trial still counts and missing GT metrics are reported, not silently rerun.

Prestart failure: saved as PRESTART_FAILURE, no scheduled slot consumed. A new
invocation starts a new scene/attempt for the same slot. After the test subprocess
is started, any failure/interruption consumes the slot and stays in the ledger.
After a computer restart, the prior unfinished attempt is retained as interrupted;
never resume an old SLAM state or replace an in-trial failure with a successful run.

The current frozen peer package has 48 passing offline tests and 3 old Member 3
boundary expectations that differ from v5.3. This known compatibility result is
documented, not hidden or fixed by changing decision thresholds/assertions.
Existing Member 2 C P6 proves rejected-first-view -> new-view workflow only; it is
not an extra labelled accuracy success or two-valid-LiDAR-view fusion proof.
This benchmark uses fixed waypoint tours, not online frontier exploration or
keepout enforcement. Keep earlier development evidence separately attributed.

Output: ~/group24_peer_trials/exports/formal_F01_A_single_....zip etc.
The archive includes manifest/schedule, cumulative all_attempts.csv, current trial
logs, raw scans/maps/summaries, GT streams and source/configuration records. Each
attempt directory remains on disk even if export or a later run is interrupted.
Per-trial exports also include prior failed/interrupted attempts so that failures
are not lost after a restart. Use --export-all for the complete final dataset.

Local validation can cover syntax, frozen sources, schedule, ledger transitions,
failure retention and result export. Actual ROS/Gazebo orchestration must first
be checked with F01 on the user's Ubuntu machine before running more slots.

Bootstrap v2, after the retained F04 prestart failure:
Observe SLAM's lifecycle state after sensor/odometry readiness. Allow normal
autostart first. If it stays unconfigured/inactive, request configure/activate
only as appropriate, at most once each, and confirm the actual active state.
Never configure/clear/reinitialize an already active SLAM node. This requests no
robot motion and changes no world, model, navigation/SLAM parameter or decision
rule. The fresh scene still goes through the same two pretrial checkpoints and
GT alignment. The startup revision and source hashes are recorded per new attempt.
The existing campaign and all earlier attempts remain intact. An optional startup
recovery is logged in bootstrap_slam.json; it is not counted as an in-trial rescan.

API/launch references for this bootstrap-only change:
https://raw.githubusercontent.com/SteveMacenski/slam_toolbox/2.8.5/launch/online_sync_launch.py
https://raw.githubusercontent.com/ros2/rcl_interfaces/jazzy/lifecycle_msgs/msg/Transition.msg
https://raw.githubusercontent.com/ros2/rcl_interfaces/jazzy/lifecycle_msgs/msg/State.msg

GT startup v3, after retained F14 prestart failure:
The old parent only parsed a recorder log saying GZ data had arrived, then sent
its second stationary checkpoint before the recorder's pose subscription/TF was
ready. A dropped startup pose could leave alignment waiting forever, because the
stationary localiser does not keep publishing new pose updates.
v3 waits for structured recorder health: actual GZ history, fresh GZ time, map/base
TF and a matched pose publisher. It then makes the same second checkpoint call.
Real pose messages arriving before initial TF/GZ readiness are temporarily held
and retried for initial alignment only. After alignment, the original recorder's
on_pose/error calculations run directly and the startup health timer is cancelled
before test motion. No third checkpoint, synthetic pose or filter/model change.
The peer gt_record.py remains frozen and unchanged; the wrapper invokes its main
and recorder class. All existing trials and schedule slots remain intact. New
attempts record bootstrap-v3-gt-readiness and its source hashes.
Readiness API reference (installed rclpy 7.1.12):
https://raw.githubusercontent.com/ros2/rclpy/7.1.12/rclpy/rclpy/subscription.py
