from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='rtg_plc_package',
            executable='rtg_plc_node',
            output='both',
            # parameters=[PathJoinSubstitution([
            #     FindPackageShare('rtg_plc_package'), 'config', 'plc_node_config.yaml'])
            # ],
        ),
    ])