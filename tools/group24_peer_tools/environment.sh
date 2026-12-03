# Source only from these wrappers; do not source the original workspace.
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH ROS_PACKAGE_PATH
source /opt/ros/jazzy/setup.bash
if [ -f "$trial_root/ws/install/local_setup.bash" ]; then
    source "$trial_root/ws/install/local_setup.bash"
fi
