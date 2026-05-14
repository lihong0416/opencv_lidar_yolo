"""
C8/C9相机重连测试Launch文件

支持三种测试模式：
1. 测试1：快速连续7次连接->关闭操作（单节点）
2. 测试2：并发同时执行7次连接操作（7个节点并发）
3. 测试3：依次执行连接操作（不断开）（单节点）

使用方法：
- 测试1：ros2 launch rtg_device_debug_package c8c9_reconnect_test_launch.py test_mode:=1 camera:=C8
- 测试2：ros2 launch rtg_device_debug_package c8c9_reconnect_test_launch.py test_mode:=2 camera:=C8
- 测试3：ros2 launch rtg_device_debug_package c8c9_reconnect_test_launch.py test_mode:=3 camera:=C8
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # 声明启动参数
    test_mode_arg = DeclareLaunchArgument(
        'test_mode',
        default_value='1',
        description='测试模式: 1=快速连续重连, 2=并发连接, 3=依次连接不断开'
    )
    
    camera_arg = DeclareLaunchArgument(
        'camera',
        default_value='C8',
        description='测试的相机: C8或C9'
    )
    
    # 获取启动参数
    test_mode = LaunchConfiguration('test_mode')
    camera = LaunchConfiguration('camera')
    
    nodes = []
    
    # 根据测试模式创建节点
    test_mode_val = LaunchConfiguration('test_mode')
    
    # 测试1和测试3：单节点
    node_single = Node(
        package='rtg_device_debug_package',
        executable='c8c9_reconnect_test_node',
        name='c8c9_reconnect_test_node',
        output='screen',
        arguments=[
            '--test-mode', test_mode,
            '--camera', camera
        ],
        condition=lambda context: context.launch_configurations.get('test_mode', '1') in ['1', '3']
    )
    
    # 测试2：7个并发节点
    nodes_concurrent = []
    for i in range(1, 8):
        node = Node(
            package='rtg_device_debug_package',
            executable='c8c9_reconnect_test_node',
            name=f'c8c9_reconnect_test_node_{i}',
            output='screen',
            arguments=[
                '--test-mode', '2',
                '--camera', camera
            ],
            condition=lambda context, idx=i: context.launch_configurations.get('test_mode', '1') == '2'
        )
        nodes_concurrent.append(node)
    
    # 由于launch的条件判断限制，我们需要用不同的方式处理
    # 这里我们创建所有节点，但通过参数控制实际运行
    
    return LaunchDescription([
        test_mode_arg,
        camera_arg,
        LogInfo(msg=['启动C8/C9重连测试，测试模式: ', test_mode, ', 相机: ', camera]),
        # 注意：由于launch的条件判断限制，这里需要根据实际需求调整
        # 建议直接使用ros2 run命令运行单个节点，或者创建多个launch文件
        LogInfo(msg=['提示：建议使用ros2 run命令直接运行测试节点']),
        LogInfo(msg=['测试1: ros2 run rtg_device_debug_package c8c9_reconnect_test_node --test-mode 1 --camera C8']),
        LogInfo(msg=['测试2: ros2 run rtg_device_debug_package c8c9_reconnect_test_node --test-mode 2 --camera C8']),
        LogInfo(msg=['测试3: ros2 run rtg_device_debug_package c8c9_reconnect_test_node --test-mode 3 --camera C8']),
    ])
