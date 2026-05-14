from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='algl_gantry_collision_detect_package',
            executable='algl_gantry_collision_area1_node_v1_1',
            output='log',
            # parameters=[PathJoinSubstitution([
            #     FindPackageShare('algl_rtg_camera_package')])
            # ],
        ),
        Node(
            package='algl_gantry_collision_detect_package',
            executable='algl_gantry_collision_area2_node_v1_1',
            output='log',
            # parameters=[PathJoinSubstitution([
            #     FindPackageShare('algl_rtg_camera_package')])
            # ],
        ),    
        Node(
            package='algl_gantry_collision_detect_package',
            executable='algl_gantry_collision_area3_node_v1_1',
            output='log',
            # parameters=[PathJoinSubstitution([
            #     FindPackageShare('algl_rtg_camera_package')])
            # ],
        ),    
        Node(
            package='algl_gantry_collision_detect_package',
            executable='algl_gantry_collision_area4_node_v1_1',
            output='log',
            # parameters=[PathJoinSubstitution([
            #     FindPackageShare('algl_rtg_camera_package')])
            # ],
        ),        
    ])