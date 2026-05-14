from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.actions import IncludeLaunchDescription

def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="algl_gantry_position_package",
                executable="algl_gantry_position_node",
                output="both",
                parameters=[
                    PathJoinSubstitution(
                        [
                            FindPackageShare("algl_gantry_position_package"),
                            # "config",
                            # "main_config.yaml",
                        ]
                    )
                ],
            ),
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [
                        PathJoinSubstitution(
                            [FindPackageShare("livox_ros_driver2"), "launch"]
                        ),
                        "msg_HAP_launch.py",
                    ]
                )
            ),
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [
                        PathJoinSubstitution(
                            [FindPackageShare("livox_ros2_driver"), "launch"]
                        ),
                        "livox_lidar_msg_launch.py",
                    ]
                )
            ),
            # IncludeLaunchDescription(
            #     PathJoinSubstitution(
            #         [
            #             PathJoinSubstitution(
            #                 [FindPackageShare("rtg_camera_package"), "launch"]
            #             ),
            #             "rtg_camera_node_launch.py",
            #         ]
            #     )
            # ),
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [
                        PathJoinSubstitution(
                            [FindPackageShare("rtg_imu_package"), "launch"]
                        ),
                        "rtg_imu_node_launch.py",
                    ]
                )
            ),
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [
                        PathJoinSubstitution(
                            [FindPackageShare("rtg_rtk_package"), "launch"]
                        ),
                        "rtg_rtk_node_launch.py",
                    ]
                )
            ),
            # IncludeLaunchDescription(
            #     PathJoinSubstitution(
            #         [
            #             PathJoinSubstitution(
            #                 [FindPackageShare("rtg_plc_package"), "launch"]
            #             ),
            #             "rtg_plc_node_launch.py",
            #         ]
            #     )
            # ),
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [
                        PathJoinSubstitution(
                            [FindPackageShare("algl_spreader_position_package"), "launch"]
                        ),
                        "spreader_position_node_launch.py",
                    ]
                )
            ),
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [
                        PathJoinSubstitution(
                            [FindPackageShare("algl_stack_scan_package"), "launch"]
                        ),
                        "stack_stack_scan_node_launch.py",
                    ]
                )
            ),
            IncludeLaunchDescription(
                PathJoinSubstitution(
                    [
                        PathJoinSubstitution(
                            [FindPackageShare("algl_stack_land_detect_package"), "launch"]
                        ),
                        "stack_land_detect_node_launch.py",
                    ]
                )
            ),
            # IncludeLaunchDescription(
            #     PathJoinSubstitution(
            #         [
            #             PathJoinSubstitution(
            #                 [FindPackageShare("algl_truck_detect_package"), "launch"]
            #             ),
            #             "truck_detect_node_launch.py",
            #         ]
            #     )
            # ),

        ]
    )
