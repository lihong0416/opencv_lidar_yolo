#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试异常上报器各个组件的显存占用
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

def test_exception_reporter_components():
    """测试异常上报器各个组件的显存占用"""
    print("=" * 60)
    print("测试异常上报器各个组件的显存占用")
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
        from rtg_common_package.exception_utils import ExceptionReporter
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
        
        print("\n3. 创建异常上报器（不包含分类器）...")
        # 直接创建ExceptionReporter，不通过create_exception_reporter
        from rtg_common_package.rtg_common_package.msg import RtgExceptionMsg
        exception_reporter = ExceptionReporter(
            node=mock_node,
            exception_publisher=mock_node.create_publisher(
                msg_type=RtgExceptionMsg,
                topic="/test/RtgExceptionMsg",
                qos_profile=10
            )
        )
        
        # 获取创建异常上报器后的显存
        after_reporter_memory, after_reporter_gpu = get_gpu_memory_usage()
        if after_reporter_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_reporter_gpu)])
            print(f"创建异常上报器后: {after_reporter_memory}MB ({gpu_info})")
            print(f"异常上报器显存增加: {after_reporter_memory - after_ros_memory}MB")
        
        print("\n4. 手动创建分类器...")
        from algorithms_package.algorithms.yolov5.predictor.cls_predictor import YOLOv5Classifier
        import importlib.util
        
        # 加载配置
        config_path = project_root / "src" / "algorithms_package" / "algorithms_package" / "configs" / "config_cls_image_quality.py"
        spec = importlib.util.spec_from_file_location("config_cls_image_quality", config_path)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)
        
        # 创建分类器
        classifier = YOLOv5Classifier.from_config(config_module)
        
        # 获取创建分类器后的显存
        after_classifier_memory, after_classifier_gpu = get_gpu_memory_usage()
        if after_classifier_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_reporter_gpu)])
            print(f"创建分类器后: {after_classifier_memory}MB ({gpu_info})")
            print(f"分类器显存增加: {after_classifier_memory - after_reporter_memory}MB")
        
        print("\n5. 注册设备...")
        exception_reporter.register_device(
            device_id='camera_test',
            exception_code=ExceptionCodeEnum.E201,
            device_name='TestCamera',
            
        )
        
        # 获取注册设备后的显存
        after_register_memory, after_register_gpu = get_gpu_memory_usage()
        if after_register_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_register_gpu)])
            print(f"注册设备后: {after_register_memory}MB ({gpu_info})")
            print(f"设备注册显存增加: {after_register_memory - after_classifier_memory}MB")
        
        print("\n6. 清理资源...")
        del classifier
        exception_reporter.destroy()
        mock_node.destroy_node()
        rclpy.shutdown()
        
        # 获取清理后的显存
        after_cleanup_memory, after_cleanup_gpu = get_gpu_memory_usage()
        if after_cleanup_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_cleanup_gpu)])
            print(f"清理资源后: {after_cleanup_memory}MB ({gpu_info})")
            print(f"清理释放显存: {after_register_memory - after_cleanup_memory}MB")
        
        print("\n" + "=" * 60)
        print("异常上报器组件显存占用分析")
        print("=" * 60)
        
        print(f"详细分解:")
        print(f"  基础模块: {after_import_memory - initial_memory}MB")
        print(f"  ROS2初始化: {after_ros_memory - after_import_memory}MB")
        print(f"  异常上报器核心: {after_reporter_memory - after_ros_memory}MB")
        print(f"  分类器: {after_classifier_memory - after_reporter_memory}MB")
        print(f"  设备注册: {after_register_memory - after_classifier_memory}MB")
        
        core_reporter_memory = after_reporter_memory - after_ros_memory
        classifier_memory = after_classifier_memory - after_reporter_memory
        
        print(f"\n核心组件显存占用:")
        print(f"  异常上报器核心: {core_reporter_memory}MB")
        print(f"  分类器: {classifier_memory}MB")
        
        if core_reporter_memory > 100:
            print(f"⚠️  异常上报器核心显存占用较大: {core_reporter_memory}MB")
            print("   可能原因: 内部使用了其他GPU资源")
        elif core_reporter_memory > 10:
            print(f"📊 异常上报器核心显存占用中等: {core_reporter_memory}MB")
        else:
            print(f"✅ 异常上报器核心显存占用较小: {core_reporter_memory}MB")
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

def test_create_exception_reporter_vs_direct():
    """对比create_exception_reporter和直接创建ExceptionReporter的显存占用"""
    print("\n" + "=" * 60)
    print("对比create_exception_reporter和直接创建ExceptionReporter")
    print("=" * 60)
    
    # 获取初始显存
    initial_memory, initial_gpu = get_gpu_memory_usage()
    if initial_memory is None:
        print("❌ 无法获取GPU显存信息")
        return
    
    gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(initial_gpu)])
    print(f"初始显存使用: {initial_memory}MB ({gpu_info})")
    
    try:
        import rclpy
        from rclpy.node import Node
        from rtg_common_package.exception_utils import create_exception_reporter, ExceptionReporter
        from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
        
        # 注意：这里不重新初始化rclpy，因为之前已经初始化过了
        
        class MockNode2(Node):
            def __init__(self):
                super().__init__('mock_node2')
        
        mock_node2 = MockNode2()
        
        print("\n1. 使用create_exception_reporter...")
        reporter1 = create_exception_reporter(
            node=mock_node2,
            topic="/test/RtgExceptionMsg1"
        )
        
        after_create_memory, after_create_gpu = get_gpu_memory_usage()
        if after_create_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_create_gpu)])
            print(f"create_exception_reporter后: {after_create_memory}MB ({gpu_info})")
            print(f"create_exception_reporter显存增加: {after_create_memory - initial_memory}MB")
        
        print("\n2. 直接创建ExceptionReporter...")
        from rtg_common_package.rtg_common_package.msg import RtgExceptionMsg
        reporter2 = ExceptionReporter(
            node=mock_node2,
            exception_publisher=mock_node2.create_publisher(
                msg_type=RtgExceptionMsg,
                topic="/test/RtgExceptionMsg2",
                qos_profile=10
            )
        )
        
        after_direct_memory, after_direct_gpu = get_gpu_memory_usage()
        if after_direct_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_direct_gpu)])
            print(f"直接创建ExceptionReporter后: {after_direct_memory}MB ({gpu_info})")
            print(f"直接创建ExceptionReporter显存增加: {after_direct_memory - after_create_memory}MB")
        
        print("\n3. 清理资源...")
        reporter1.destroy()
        reporter2.destroy()
        mock_node2.destroy_node()
        rclpy.shutdown()
        
        after_cleanup_memory, after_cleanup_gpu = get_gpu_memory_usage()
        if after_cleanup_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_cleanup_gpu)])
            print(f"清理资源后: {after_cleanup_memory}MB ({gpu_info})")
            print(f"清理释放显存: {after_direct_memory - after_cleanup_memory}MB")
        
        print("\n" + "=" * 60)
        print("对比结果")
        print("=" * 60)
        
        create_memory = after_create_memory - initial_memory
        direct_memory = after_direct_memory - after_create_memory
        
        print(f"create_exception_reporter显存占用: {create_memory}MB")
        print(f"直接创建ExceptionReporter显存占用: {direct_memory}MB")
        
        if create_memory > direct_memory:
            print(f"⚠️  create_exception_reporter比直接创建多占用: {create_memory - direct_memory}MB")
            print("   原因: create_exception_reporter内部创建了分类器")
        else:
            print(f"✅ 两者显存占用相同")
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

def main():
    """主函数"""
    print("异常上报器组件显存占用详细测试")
    print("此脚本将测试异常上报器各个组件的显存占用")
    
    test_exception_reporter_components()
    test_create_exception_reporter_vs_direct()
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)

if __name__ == "__main__":
    main()
