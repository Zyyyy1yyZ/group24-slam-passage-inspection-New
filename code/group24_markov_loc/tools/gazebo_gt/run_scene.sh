#!/usr/bin/env bash
# Terminal 1: start Gazebo + TurtleBot3 Waffle + SLAM Toolbox + Nav2 + RViz for Scene B or C.
# Usage: bash ~/group24_gt/run_scene.sh B      (or C)
# Same world, spawn pose and Nav2 parameters as Member 1's autonomous runs.
set +u
source /opt/ros/jazzy/setup.bash
DIR=$(cd "$(dirname "$0")" && pwd)
SCENE=${1:-B}
case "$SCENE" in
  B|b) WORLD=$DIR/worlds/scene_b_threshold_doors.sdf.xacro
       PARAMS=$DIR/config/nav2_scene_b_exploration.yaml; X=-2.0; Y=0.0 ;;
  C|c) WORLD=$DIR/worlds/scene_c_multiroom_obstacles.sdf.xacro
       PARAMS=$DIR/config/nav2_scene_c_tf_clean.yaml;    X=-4.0; Y=-3.0 ;;
  *) echo "Usage: $0 B|C"; exit 1 ;;
esac
echo "Scene $SCENE  spawn world=($X, $Y)  world=$WORLD"
ros2 launch nav2_bringup tb3_simulation_launch.py \
  slam:=True headless:=False use_composition:=False \
  world:="$WORLD" params_file:="$PARAMS" x_pose:=$X y_pose:=$Y
