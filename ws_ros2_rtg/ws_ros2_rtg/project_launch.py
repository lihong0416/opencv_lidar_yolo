from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.actions import IncludeLaunchDescription


def generate_launch_description():
    return LaunchDescription(
        [
            # Node(
            #     package="algl_spreader_position_package",
            #     executable="algl_spreader_position_node",
            #     output="both",
            #     # parameters=[os.path.join(os.getenv('HOME'), 'ws_ros2_rtg', 'config', 'axis_camera_params.yaml')]
            # # ),
            # Node(
            #     package="algl_gantry_position_package",
            #     executable="algl_gantry_position_node",
            #     output="both",
            #     # parameters=[os.path.join(os.getenv('HOME'), 'ws_ros2_rtg', 'config', 'axis_camera_params.yaml')]
            # ),
            # Node(
            #     package="algl_stack_scan_package",
            #     executable="algl_stack_scan_node",
            #     output="screen",
            #     # parameters=[os.path.join(os.getenv('HOME'), 'ws_ros2_rtg', 'config', 'axis_camera_params.yaml')]
            # ),
            # Node(
            #     package="algl_gantry_collision_detect_package",
            #     executable="algl_gantry_collision_detect_node",
            #     output="both",
            #     # parameters=[os.path.join(os.getenv('HOME'), 'ws_ros2_rtg', 'config', 'axis_camera_params.yaml')]
            # ),
            # Node(
            #     package="rtg_camera_package",
            #     executable="rtg_camera_node",
            #     output="both",
            # ),
            # IncludeLaunchDescription(
            #     PathJoinSubstitution(
            #         [
            #             PathJoinSubstitution(
            #                 [FindPackageShare("livox_ros2_driver"), "launch"]
            #             ),
            #             "livox_lidar_msg_launch.py",
            #         ]
            #     )
            # ),
            # Node(
            #     package='rtg_imu_package',
            #     executable='rtg_imu_node',
            #     output='both',
            #     # parameters=[os.path.join(os.getenv('HOME'), 'ws_ros2_rtg', 'config', 'rtg_main_params.yaml')]
            # ),
            # Node(
            #     package='rtg_main_package',
            #     executable='rtg_main_node',
            #     output='both',
            # #     # parameters=[os.path.join(os.getenv('HOME'), 'ws_ros2_rtg', 'config', 'rtg_main_params.yaml')]
            # ),
            # Node(
            #     package='algl_stack_scan_package',
            #     executable='algl_stack_scan_node',
            #     output='both',
            # #     # parameters=[os.path.join(os.getenv('HOME'), 'ws_ros2_rtg', 'config', 'rtg_main_params.yaml')]
            # ),
            # Node(
            #     package='cpp_sub_test',
            #     executable='cpp_sub_test',
            #     output='both',
            # ),
            # Node(
            #     package='cpp_data_sync_package',
            #     executable='cpp_data_sync_package',
            #     output='both',
            # ),
            Node(
                package='algl_truck_ocr_package',
                executable='algl_truck_ocr_node',
                output='both',
            ),
            # Node(
            #     package='rtg_rtk_package',
            #     executable='rtg_rtk_node',
            #     output='both',
            #     # parameters=[os.path.join(os.getenv('HOME'), 'ws_ros2_rtg', 'config', 'rtg_main_params.yaml')]
            # ),
            # Node(
            #     package='rtg_plc_package',
            #     executable='rtg_plc_node',
            #     output='both',
            #     # parameters=[os.path.join(os.getenv('HOME'), 'ws_ros2_rtg', 'config', 'rtg_main_params.yaml')]
            # ),
            # Node(
            #     package="rtg_device_debug_package",
            #     executable="rtg_device_debug_node",
            #     output="both",
            #     parameters=[
            #         PathJoinSubstitution(
            #             [
            #                 FindPackageShare("rtg_device_debug_package"),
            #                 "config",
            #                 "device_debug_config.yaml",
            #             ]
            #         )
            #     ],
            # ),
            # 添加更多节点
        ]
    )