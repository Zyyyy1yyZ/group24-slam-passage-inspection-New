import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory("group24_markov_loc"), "config", "markov_loc.yaml")
    use_sim_time = LaunchConfiguration("use_sim_time")
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        Node(package="group24_markov_loc", executable="markov_localiser", name="markov_localiser",
             output="screen", parameters=[params, {"use_sim_time": use_sim_time}]),
    ])
