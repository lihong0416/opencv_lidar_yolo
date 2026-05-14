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
                executable="pavo2_npy_save_node_40",
                output='log',
            ),
            Node(
                package="rtg_device_debug_package",
                executable="pavo2_npy_save_node_41",
                output='log',
            ),
            Node(
                package="rtg_device_debug_package",
                executable="pavo2_npy_save_node_42",
                output='log',
            ),
            Node(
                package="rtg_device_debug_package",
                executable="pavo2_npy_save_node_43",
                output='log',
            ),
            Node(
                package="rtg_device_debug_package",
                executable="pavo2_npy_save_node_44",
                output='log',
            ),
            Node(
                package="rtg_device_debug_package",
                executable="pavo2_npy_save_node_45",
                output='log',
            ),
        ]
    )
