#!/usr/bin/env bash
# Terminal 1: Gazebo + TurtleBot3 Waffle + SLAM Toolbox + Nav2 + RViz.   Usage: bash ~/group24_full/run_scene.sh A|B|C
# Worlds, spawn poses and Nav2 parameters are Member 1's (Scene A uses the Scene B parameters: same robot).
set +u
source /opt/ros/jazzy/setup.bash
DIR=$(cd "$(dirname "$0")" && pwd)
case "${1:-}" in
  A|a) WORLD=$DIR/worlds/scene_a_two_rooms.sdf.xacro;          PARAMS=$DIR/config/nav2_scene_b_exploration.yaml; X=-2.0; Y=0.0 ;;
  B|b) WORLD=$DIR/worlds/scene_b_threshold_doors.sdf.xacro;    PARAMS=$DIR/config/nav2_scene_b_exploration.yaml; X=-2.0; Y=0.0 ;;
  C|c) WORLD=$DIR/worlds/scene_c_multiroom_obstacles.sdf.xacro; PARAMS=$DIR/config/nav2_scene_c_tf_clean.yaml;    X=-4.0; Y=-3.0 ;;
  *) echo "Usage: $0 A|B|C"; exit 1 ;;
esac
echo "Scene $1  spawn world=($X, $Y)"
ros2 launch nav2_bringup tb3_simulation_launch.py slam:=True headless:=False use_composition:=False \
  world:="$WORLD" params_file:="$PARAMS" x_pose:=$X y_pose:=$Y
