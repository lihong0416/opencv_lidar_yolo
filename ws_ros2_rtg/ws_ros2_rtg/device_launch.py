from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.actions import IncludeLaunchDescription


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="rtg_camera_package",
                executable="rtg_camera_node",
                output="both",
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
                            [FindPackageShare("rtg_plc_package"), "launch"]
                        ),
                        "rtg_plc_node_launch.py",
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
            # Node(
            #     package='rtg_main_package',
            #     executable='rtg_main_node',
            #     output='both',
            #     # parameters=[os.path.join(os.getenv('HOME'), 'ws_ros2_rtg', 'config', 'rtg_main_params.yaml')]
            # ),
            # 添加更多节点
        ]
    )
