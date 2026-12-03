#!/usr/bin/env bash
# Terminal 2: start the Markov localiser (Member 2) once Gazebo/RViz show the robot and the map.
set +u
source /opt/ros/jazzy/setup.bash
source ~/group24_ws/install/setup.bash
ros2 launch group24_markov_loc markov_loc.launch.py use_sim_time:=true
