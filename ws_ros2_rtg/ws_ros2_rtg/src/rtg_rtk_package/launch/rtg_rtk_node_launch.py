from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='rtg_rtk_package',
            executable='rtg_rtk_node',
            output='both',
            # parameters=[PathJoinSubstitution([
            #     FindPackageShare('rtg_rtk_package'), 'config', 'rtk_node_config.yaml'])
            # ],
        ),
    ])