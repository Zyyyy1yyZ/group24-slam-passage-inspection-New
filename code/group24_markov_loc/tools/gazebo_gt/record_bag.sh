#!/usr/bin/env bash
# Terminal 5 (optional): record the raw sensor data so the run can be replayed offline.
# Usage: bash ~/group24_gt/record_bag.sh C      Stop with Ctrl+C after the tour.
set +u
source /opt/ros/jazzy/setup.bash
mkdir -p ~/group24_gt/bags
ros2 bag record -o ~/group24_gt/bags/scene_${1:-X}_$(date +%H%M%S) \
  /scan /odom /tf /tf_static /map /clock /markov_loc/pose /markov_loc/status
