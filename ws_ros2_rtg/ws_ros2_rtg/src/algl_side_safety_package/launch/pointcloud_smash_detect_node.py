from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='algl_side_safety_package',
            executable='pointcloud_smash_detect_node',
            output='both',
            # parameters=[PathJoinSubstitution([
            #     FindPackageShare('algl_rtg_camera_package')])
            # ],
        ),

    ])