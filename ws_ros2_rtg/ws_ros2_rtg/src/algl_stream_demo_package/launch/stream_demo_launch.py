from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='algl_stream_demo_package',
            executable='unified_infer_client_demo_node',
            output='both',
        )
    ])