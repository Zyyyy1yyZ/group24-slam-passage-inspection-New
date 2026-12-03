Member 2 v5.3 independent reproduction (2026-11-28)

This wrapper installs an unchanged copy of group24_full_test.zip into a new,
timestamped ~/group24_peer_trials/v53_... directory. It never calls install_full.sh,
never changes ~/group24_ws source/build/install, and never changes .bashrc.
The peer algorithms, worlds, waypoints and Nav2 configs remain byte-for-byte unchanged.
In particular the peer config retains BT timeout=20 and precise SLAM check=false;
the previous original workspace's successful recovery used 1000 and true.
The first A run is a development reproduction, not one of the formal repeated trials.
It is not frontier exploration or a keepout enforcement test.

1. Stop the old localiser with Ctrl+C in its own terminal, then stop the old
   simulation with Ctrl+C in its terminal; wait for Gazebo/RViz to close.
2. bash ~/group24_peer_tools/install.sh
3. Terminal 1: bash ~/group24_peer_tools/run.sh scene A
4. Once the robot and initial map appear, Terminal 2:
   bash ~/group24_peer_tools/run.sh loc
5. Once localiser status prints, Terminal 3:
   bash ~/group24_peer_tools/run.sh test A selective

After test completion the result archive is printed automatically, even when
the test command exits with an error. Export folder: ~/group24_peer_trials/exports.
To export current logs manually: bash ~/group24_peer_tools/run.sh collect A
This captures the independent install/simulation/localiser/test logs, configuration,
original peer file hashes, map snapshot, raw scans and summary results available.
It does not record a Gazebo localisation ground-truth trajectory in this first smoke run.
For subsequent scenes always stop and restart the simulation and localiser so each
run has a fresh SLAM session. Do not reuse a built map for a fresh-run comparison.

Local checks cover shell/Python syntax, original archive checksums, peer offline
self-check and packaged unit tests. ROS, Gazebo and colcon execution still require
the user's Ubuntu computer. A successful offline test is not a successful live run.
Offline result: 48 passed, 3 failed. All 37 Member 2 tests passed. Three Member 3
tests expect CONFIRMED_SAFE for a two-point 0.56 m observation; the v5.3 model gives
UNCERTAIN because its pessimistic bound is below 0.51 m. These failures are not
fixed or suppressed. See offline_validation.json. Review the protocol before
using this version for a formal repeated experiment.
