#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试异常上报器的显存占用
"""

import subprocess
import time
import sys
import os
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

def get_gpu_memory_usage():
    """获取GPU显存使用情况"""
    try:
        result = subprocess.run([
            'nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            memory_usage = [int(x.strip()) for x in result.stdout.strip().split('\n')]
            total_memory = sum(memory_usage)
            return total_memory, memory_usage
        else:
            return None, None
    except Exception as e:
        print(f"获取GPU显存使用情况失败: {e}")
        return None, None

def test_simple_exception_reporter():
    """简单测试异常上报器的显存占用"""
    print("=" * 60)
    print("简单测试异常上报器的显存占用")
    print("=" * 60)
    
    # 获取初始显存
    initial_memory, initial_gpu = get_gpu_memory_usage()
    if initial_memory is None:
        print("❌ 无法获取GPU显存信息")
        return
    
    gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(initial_gpu)])
    print(f"初始显存使用: {initial_memory}MB ({gpu_info})")
    
    try:
        print("\n1. 导入基础模块...")
        import rclpy
        from rclpy.node import Node
        from rtg_common_package.exception_utils import create_exception_reporter
        from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
        
        # 获取导入基础模块后的显存
        after_import_memory, after_import_gpu = get_gpu_memory_usage()
        if after_import_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_import_gpu)])
            print(f"导入基础模块后: {after_import_memory}MB ({gpu_info})")
            print(f"基础模块显存增加: {after_import_memory - initial_memory}MB")
        
        print("\n2. 初始化ROS2...")
        rclpy.init()
        
        class MockNode(Node):
            def __init__(self):
                super().__init__('mock_node')
        
        mock_node = MockNode()
        
        # 获取初始化ROS2后的显存
        after_ros_memory, after_ros_gpu = get_gpu_memory_usage()
        if after_ros_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_ros_gpu)])
            print(f"初始化ROS2后: {after_ros_memory}MB ({gpu_info})")
            print(f"ROS2初始化显存增加: {after_ros_memory - after_import_memory}MB")
        
        print("\n3. 创建异常上报器...")
        exception_reporter = create_exception_reporter(
            node=mock_node,
            topic="/test/RtgExceptionMsg"
        )
        
        # 获取创建异常上报器后的显存
        after_reporter_memory, after_reporter_gpu = get_gpu_memory_usage()
        if after_reporter_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_reporter_gpu)])
            print(f"创建异常上报器后: {after_reporter_memory}MB ({gpu_info})")
            print(f"异常上报器显存增加: {after_reporter_memory - after_ros_memory}MB")
        
        print("\n4. 注册多个设备...")
        # 注册多个相机设备，模拟真实场景
        for i in range(4):
            exception_reporter.register_device(
                device_id=f'camera_{i}',
                exception_code=ExceptionCodeEnum.E201,
                device_name=f'TestCamera{i}',
                
            )
        
        # 获取注册多个设备后的显存
        after_register_memory, after_register_gpu = get_gpu_memory_usage()
        if after_register_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_register_gpu)])
            print(f"注册多个设备后: {after_register_memory}MB ({gpu_info})")
            print(f"注册多个设备显存增加: {after_register_memory - after_reporter_memory}MB")
        
        print("\n5. 模拟数据回调...")
        import numpy as np
        from rtg_common_package.base.camera_base import FrameStruct
        
        # 创建测试图像
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        frame_struct = FrameStruct(frame=test_image, timestamp=time.time())
        
        # 模拟多次回调
        for i in range(20):
            for j in range(4):
                exception_reporter.update_callback_heartbeat(f'camera_{j}', frame_struct)
            time.sleep(0.1)
        
        # 获取模拟回调后的显存
        after_callback_memory, after_callback_gpu = get_gpu_memory_usage()
        if after_callback_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_callback_gpu)])
            print(f"模拟回调后: {after_callback_memory}MB ({gpu_info})")
            print(f"模拟回调显存增加: {after_callback_memory - after_register_memory}MB")
        
        print("\n6. 清理资源...")
        exception_reporter.destroy()
        mock_node.destroy_node()
        rclpy.shutdown()
        
        # 获取清理后的显存
        after_cleanup_memory, after_cleanup_gpu = get_gpu_memory_usage()
        if after_cleanup_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_cleanup_gpu)])
            print(f"清理资源后: {after_cleanup_memory}MB ({gpu_info})")
            print(f"清理释放显存: {after_callback_memory - after_cleanup_memory}MB")
        
        print("\n" + "=" * 60)
        print("异常上报器显存占用分析")
        print("=" * 60)
        
        print(f"详细分解:")
        print(f"  基础模块: {after_import_memory - initial_memory}MB")
        print(f"  ROS2初始化: {after_ros_memory - after_import_memory}MB")
        print(f"  异常上报器创建: {after_reporter_memory - after_ros_memory}MB")
        print(f"  注册多个设备: {after_register_memory - after_reporter_memory}MB")
        print(f"  模拟回调: {after_callback_memory - after_register_memory}MB")
        
        total_increase = after_callback_memory - initial_memory
        print(f"\n异常上报器总显存占用: {total_increase}MB")
        
        if total_increase > 1000:
            print(f"⚠️  异常上报器显存占用较大: {total_increase}MB")
            print("   可能原因: 内部重复加载了分类模型或其他GPU资源")
        elif total_increase > 100:
            print(f"📊 异常上报器显存占用中等: {total_increase}MB")
        else:
            print(f"✅ 异常上报器显存占用较小: {total_increase}MB")
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

def main():
    """主函数"""
    print("异常上报器显存占用简单测试")
    print("此脚本将测试异常上报器的显存占用")
    
    test_simple_exception_reporter()
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)

if __name__ == "__main__":
    main()
