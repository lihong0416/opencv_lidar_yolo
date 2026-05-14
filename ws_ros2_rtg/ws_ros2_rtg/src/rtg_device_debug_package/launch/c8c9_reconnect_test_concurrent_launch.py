"""
C8/C9相机重连测试 - 并发测试Launch文件

用于测试2：并发同时执行7次连接操作
启动7个节点同时连接同一相机

使用方法：
ros2 launch rtg_device_debug_package c8c9_reconnect_test_concurrent_launch.py camera:=C8
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # 声明启动参数
    camera_arg = DeclareLaunchArgument(
        'camera',
        default_value='C8',
        description='测试的相机: C8或C9'
    )
    
    # 获取启动参数
    camera = LaunchConfiguration('camera')
    
    # 创建7个并发节点
    nodes = []
    for i in range(1, 8):
        node = Node(
            package='rtg_device_debug_package',
            executable='c8c9_reconnect_test_node',
            name=f'c8c9_reconnect_test_node_{i}',
            output='screen',
            arguments=[
                '--test-mode', '2',
                '--camera', camera
            ]
        )
        nodes.append(node)
    
    return LaunchDescription([
        camera_arg,
        LogInfo(msg=['启动C8/C9并发连接测试，相机: ', camera]),
        LogInfo(msg=['将同时启动7个节点进行并发连接测试']),
        *nodes
    ])
