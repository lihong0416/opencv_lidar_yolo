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
                executable="pcd_save_node_6",
                output='log',
            ),
            Node(
                package="rtg_device_debug_package",
                executable="pcd_save_node_7",
                output='log',
            ),
            Node(
                package="rtg_device_debug_package",
                executable="pcd_save_node_8",
                output='log',
            ),
            Node(
                package="rtg_device_debug_package",
                executable="pcd_save_node_9",
                output='log',
            ),
        ]
    )
