from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='algl_side_safety_package',
            executable='40ft_side_safe_node',
            output='both',
            # parameters=[PathJoinSubstitution([
            #     FindPackageShare('algl_rtg_camera_package')])
            # ],
        ),

        # Node(
        #     package='algl_person_detect_package',
        #     executable='algl_person_detect_spreader_node',
        #     output='both',
        #     # parameters=[PathJoinSubstitution([
        #     #     FindPackageShare('algl_rtg_camera_package')])
        #     # ],
        # ),

        # Node(
        #     package='algl_person_detect_package',
        #     executable='test',
        #     output='both',
        #     # parameters=[PathJoinSubstitution([
        #     #     FindPackageShare('algl_rtg_camera_package')])
        #     # ],
        # )

        # Node(
        #     package='algl_person_detect_package',
        #     executable='test_new',
        #     output='both',
        #     # parameters=[PathJoinSubstitution([
        #     #     FindPackageShare('algl_rtg_camera_package')])
        #     # ],
        # )
    ])