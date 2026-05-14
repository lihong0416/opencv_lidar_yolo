from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='algl_gantry_collision_detect_package',
            executable='algl_gantry_collision_detect_node_v2',
            output='log',
            # parameters=[PathJoinSubstitution([
            #     FindPackageShare('algl_rtg_camera_package')])
            # ],
        ),
        Node(
            package='algl_gantry_collision_detect_package',
            executable='algl_gantry_side_truck_detect_node_v2',
            output='log',
            # parameters=[PathJoinSubstitution([
            #     FindPackageShare('algl_rtg_camera_package')])
            # ],
        ),      
    ])