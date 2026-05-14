from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.actions import IncludeLaunchDescription


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="rtg_device_debug_package",
                executable="gantry_data_collect_node",
                output="both",
                name="gantry_data_collect_node",
            ),
        ]
    )
