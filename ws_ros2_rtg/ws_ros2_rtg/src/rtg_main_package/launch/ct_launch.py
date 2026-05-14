from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.actions import IncludeLaunchDescription

def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="rtg_main_package",
                executable="rtg_ct_node",
                output="both",
                parameters=[
                    PathJoinSubstitution(
                        [
                            FindPackageShare("rtg_main_package"),
                            # "config",
                            # "main_config.yaml",
                        ]
                    )
                ],
            ),
        ]
    )
