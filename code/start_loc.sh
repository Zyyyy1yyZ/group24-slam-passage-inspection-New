#!/usr/bin/env bash
# Terminal 2: Member 2's Markov localiser v5.3 (start when RViz shows the robot and the first map).
set +u
source /opt/ros/jazzy/setup.bash
source ~/group24_ws/install/setup.bash
ros2 launch group24_markov_loc markov_loc.launch.py use_sim_time:=true
