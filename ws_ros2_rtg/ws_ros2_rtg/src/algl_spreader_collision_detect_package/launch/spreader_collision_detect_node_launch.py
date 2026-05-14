from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='algl_spreader_collision_detect_package',
            executable='algl_spreader_collision_detect_node',
            output='both',
        )
    ])