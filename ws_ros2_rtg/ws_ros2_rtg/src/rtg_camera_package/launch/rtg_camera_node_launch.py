from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='rtg_camera_package',
            executable='rtg_camera_node',
            output='both',
            parameters=[PathJoinSubstitution([
                FindPackageShare('rtg_camera_package'), 'config', 'camera_node_config.yaml'])
            ],
        )
    ])