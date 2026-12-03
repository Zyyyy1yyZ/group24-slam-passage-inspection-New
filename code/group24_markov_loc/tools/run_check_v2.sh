#!/usr/bin/env bash
# Group 24 / Member 2 - one-shot check of the Markov localisation package in WSL Ubuntu.
# Usage (in the Ubuntu terminal, with Gazebo + SLAM already running if you want the live test):
#   bash /mnt/c/Users/86195/Downloads/run_check_v2.sh   (add "quick" to skip the offline experiment)
# Optional: first argument = path to group24_markov_loc.zip
set +u   # ROS setup scripts use unset variables
WIN_DL=/mnt/c/Users/86195/Downloads
[ "${1:-}" = quick ] && { QUICK=1; shift; }
ZIP=${1:-$(ls -t $WIN_DL/group24_markov_loc*.zip 2>/dev/null | head -1)}
LOG=$HOME/group24_check.log
exec > >(tee "$LOG") 2>&1

section() { echo; echo "===== $* ====="; }
have_topic() { grep -qx "$1" /tmp/g24_topics.txt 2>/dev/null; }

section "1 environment"
date
(lsb_release -ds 2>/dev/null || cat /etc/os-release | head -2)
if [ -z "${ROS_DISTRO:-}" ] && [ -f /opt/ros/jazzy/setup.bash ]; then
  source /opt/ros/jazzy/setup.bash
fi
echo "ROS_DISTRO=${ROS_DISTRO:-NOT SET}"
python3 --version
python3 -c "import numpy, scipy; print('numpy', numpy.__version__, '| scipy', scipy.__version__)" || echo "MISSING: numpy/scipy  -> sudo apt install python3-numpy python3-scipy"
python3 -c "import pytest; print('pytest', pytest.__version__)" || echo "MISSING: pytest -> sudo apt install python3-pytest"
python3 -c "import matplotlib; print('matplotlib', matplotlib.__version__)" || echo "MISSING: matplotlib -> sudo apt install python3-matplotlib (only needed for experiments)"
command -v colcon >/dev/null && echo "colcon OK" || echo "MISSING: colcon -> sudo apt install python3-colcon-common-extensions"
command -v unzip >/dev/null || { echo "MISSING: unzip -> sudo apt install unzip"; exit 1; }

section "2 unpack package"
if [ ! -f "$ZIP" ]; then echo "ZIP NOT FOUND at $ZIP (download group24_markov_loc.zip into Windows Downloads)"; exit 1; fi
mkdir -p "$HOME/group24_ws/src"
cd "$HOME/group24_ws/src" && rm -rf group24_markov_loc && unzip -q -o "$ZIP" && echo "unpacked to $HOME/group24_ws/src/group24_markov_loc"

section "3 unit tests (no ROS needed)"
cd "$HOME/group24_ws/src/group24_markov_loc"
python3 -m pytest test -q 2>&1 | tail -15

section "4 offline experiment E1 (about 1 minute)"
if [ "${QUICK:-0}" = 1 ]; then
  echo "skipped (quick mode)"
elif python3 -c "import matplotlib" 2>/dev/null; then
  timeout 300 python3 -m sim.run_experiments E1 2>&1 | tail -4
else
  echo "skipped (matplotlib missing)"
fi

section "5 colcon build"
if [ -n "${ROS_DISTRO:-}" ] && command -v colcon >/dev/null; then
  cd "$HOME/group24_ws" && colcon build --packages-select group24_markov_loc 2>&1 | tail -8
  source "$HOME/group24_ws/install/setup.bash"
  ros2 pkg executables group24_markov_loc
else
  echo "skipped (ROS 2 or colcon not available)"
fi

section "6 live ROS graph (Gazebo + SLAM must be running)"
if [ -n "${ROS_DISTRO:-}" ]; then
  timeout 15 ros2 topic list > /tmp/g24_topics.txt 2>&1
  cat /tmp/g24_topics.txt
  for t in /map /odom /scan /clock; do
    if have_topic "$t"; then echo "FOUND $t: $(timeout 8 ros2 topic info $t 2>/dev/null | head -1)"; else echo "MISSING $t"; fi
  done
  echo "--- /odom and /scan publishers (QoS) ---"
  timeout 8 ros2 topic info /odom -v 2>/dev/null | grep -E "Node name|Reliability|Durability" | head -6
  timeout 8 ros2 topic info /scan -v 2>/dev/null | grep -E "Node name|Reliability|Durability" | head -6
  echo "--- /scan frame_id ---"
  timeout 8 ros2 topic echo /scan --once 2>/dev/null | grep -m1 frame_id
  echo "--- TF map -> base_link (SLAM pose) ---"
  timeout 6 ros2 run tf2_ros tf2_echo map base_link 2>&1 | head -6
  echo "--- TF frames seen ---"
  timeout 6 ros2 topic echo /tf --once 2>/dev/null | grep -E "frame_id" | sort -u | head -20
fi

section "7 run the Markov localiser for 60 s (drive the robot during this time!)"
if [ -n "${ROS_DISTRO:-}" ] && have_topic /scan && have_topic /odom && have_topic /map; then
  SIMTIME=false; have_topic /clock && SIMTIME=true
  echo "use_sim_time=$SIMTIME"
  ros2 launch group24_markov_loc markov_loc.launch.py use_sim_time:=$SIMTIME > /tmp/g24_node.log 2>&1 &
  NODE=$!
  sleep 5
  cat > /tmp/g24_listen.py <<'PY'
import json, time, rclpy
from std_msgs.msg import String
rclpy.init()
n = rclpy.create_node("g24_status_listener")
out = open("/tmp/g24_status.txt", "w")
n.create_subscription(String, "/markov_loc/status", lambda m: (out.write(m.data + "\n"), out.flush()), 50)
end = time.time() + 55
while time.time() < end:
    rclpy.spin_once(n, timeout_sec=0.2)
out.close()
PY
  python3 /tmp/g24_listen.py
  kill $NODE 2>/dev/null; sleep 2; pkill -f markov_localiser 2>/dev/null
  echo "--- node log ---"; tail -40 /tmp/g24_node.log
  echo "--- status summary ---"
  python3 - <<'PY'
import json, collections
msgs = []
for line in open('/tmp/g24_status.txt'):
    line = line.strip()
    if line.startswith('{'):
        try: msgs.append(json.loads(line))
        except Exception: pass
print('status messages:', len(msgs))
if msgs:
    print('status counts:', dict(collections.Counter(m['status'] for m in msgs)))
    print('slam_consistent counts:', dict(collections.Counter(str(m.get('slam_consistent')) for m in msgs)))
    sx = [m['sigma_xy'] for m in msgs]
    print('sigma_xy  min/median/max: %.3f / %.3f / %.3f' % (min(sx), sorted(sx)[len(sx)//2], max(sx)))
    for m in msgs[-5:]:
        print({k: m[k] for k in ('status', 'x', 'y', 'theta', 'sigma_xy', 'scan_fit', 'slam_consistent', 'slam_mahalanobis_sq')})
PY
else
  echo "skipped: need /scan, /odom and /map (start Gazebo with the robot and SLAM Toolbox first)"
fi

section "done"
cp "$LOG" "$WIN_DL/group24_check.log" 2>/dev/null && echo "log copied to Windows Downloads\\group24_check.log"
