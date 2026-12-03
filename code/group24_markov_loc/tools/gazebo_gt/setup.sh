#!/usr/bin/env bash
# Run once: unpack the test bundle to ~/group24_gt and check that everything needed is installed.
# Usage: bash /mnt/c/Users/86195/Downloads/setup.sh     (with group24_gazebo_test.zip also in Downloads)
set +u
source /opt/ros/jazzy/setup.bash
ZIP=${1:-$(ls -t /mnt/c/Users/86195/Downloads/group24_gazebo_test*.zip 2>/dev/null | head -1)}
[ -f "$ZIP" ] || { echo "group24_gazebo_test.zip not found in Downloads"; exit 1; }
rm -rf ~/group24_gt && mkdir -p ~/group24_gt && unzip -q -o "$ZIP" -d ~/group24_gt
echo "Unpacked to ~/group24_gt"
MISSING=""
for p in nav2_bringup nav2_minimal_tb3_sim slam_toolbox ros_gz_bridge group24_markov_loc; do
  if [ "$p" = group24_markov_loc ]; then source ~/group24_ws/install/setup.bash 2>/dev/null; fi
  if ros2 pkg prefix $p >/dev/null 2>&1; then echo "OK      $p"; else echo "MISSING $p"; MISSING="$MISSING $p"; fi
done
python3 -c "import matplotlib" 2>/dev/null && echo "OK      matplotlib" || echo "MISSING matplotlib (optional, for the plot): sudo apt install -y python3-matplotlib"
if [ -n "$MISSING" ]; then
  echo
  echo "Install the missing ones, e.g.:"
  for p in $MISSING; do
    case $p in
      group24_markov_loc) echo "  (rebuild your package: cd ~/group24_ws && colcon build --packages-select group24_markov_loc)";;
      *) echo "  sudo apt install -y ros-jazzy-${p//_/-}";;
    esac
  done
else
  echo; echo "All good. Next: bash ~/group24_gt/run_scene.sh B"
fi
