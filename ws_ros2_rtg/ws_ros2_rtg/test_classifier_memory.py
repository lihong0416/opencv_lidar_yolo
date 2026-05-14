#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单独测试图像质量分类模型的显存占用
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

def test_classifier_memory():
    """测试分类模型的显存占用"""
    print("=" * 60)
    print("图像质量分类模型显存占用测试")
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
        import torch
        import cv2
        import numpy as np
        
        # 获取导入基础模块后的显存
        after_import_memory, after_import_gpu = get_gpu_memory_usage()
        if after_import_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_import_gpu)])
            print(f"导入基础模块后: {after_import_memory}MB ({gpu_info})")
            print(f"基础模块显存增加: {after_import_memory - initial_memory}MB")
        
        print("\n2. 导入YOLOv5相关模块...")
        from algorithms_package.algorithms.yolov5.predictor.cls_predictor import YOLOv5Classifier
        from algorithms_package.algorithms.yolov5.yolo_utils.torch_utils import select_device
        from algorithms_package.algorithms.yolov5.yolo_utils.general import check_img_size
        from algorithms_package.algorithms.yolov5.yolo_utils.augmentations import classify_transforms
        from algorithms_package.algorithms.yolov5.models.common import DetectMultiBackend
        
        # 获取导入YOLOv5模块后的显存
        after_yolo_memory, after_yolo_gpu = get_gpu_memory_usage()
        if after_yolo_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_yolo_gpu)])
            print(f"导入YOLOv5模块后: {after_yolo_memory}MB ({gpu_info})")
            print(f"YOLOv5模块显存增加: {after_yolo_memory - after_import_memory}MB")
        
        print("\n3. 加载配置文件...")
        # 直接导入配置文件
        import importlib.util
        config_path = project_root / "src" / "algorithms_package" / "algorithms_package" / "configs" / "config_cls_image_quality.py"
        spec = importlib.util.spec_from_file_location("config_cls_image_quality", config_path)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)
        
        print(f"模型路径: {config_module.YOLO_WEIGHT_PATH}")
        print(f"设备: {config_module.YOLO_DEVICE}")
        print(f"类别: {config_module.YOLO_CLASSES}")
        
        # 获取加载配置后的显存
        after_config_memory, after_config_gpu = get_gpu_memory_usage()
        if after_config_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_config_gpu)])
            print(f"加载配置后: {after_config_memory}MB ({gpu_info})")
            print(f"配置加载显存增加: {after_config_memory - after_yolo_memory}MB")
        
        print("\n4. 创建分类器...")
        classifier = YOLOv5Classifier.from_config(config_module)
        
        # 获取创建分类器后的显存
        after_classifier_memory, after_classifier_gpu = get_gpu_memory_usage()
        if after_classifier_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_classifier_gpu)])
            print(f"创建分类器后: {after_classifier_memory}MB ({gpu_info})")
            print(f"分类器显存增加: {after_classifier_memory - after_config_memory}MB")
        
        print("\n5. 测试推理...")
        # 创建测试图像
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # 进行推理测试
        for i in range(5):
            predictions = classifier.infer([test_image])
            if predictions and len(predictions) > 0 and len(predictions[0]) > 0:
                class_id, class_name, confidence = predictions[0][0]
                print(f"  推理 {i+1}: {class_name} (置信度: {confidence:.4f})")
            else:
                print(f"  推理 {i+1}: 无结果")
        
        # 获取推理后的显存
        after_inference_memory, after_inference_gpu = get_gpu_memory_usage()
        if after_inference_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_inference_gpu)])
            print(f"推理测试后: {after_inference_memory}MB ({gpu_info})")
            print(f"推理显存增加: {after_inference_memory - after_classifier_memory}MB")
        
        print("\n6. 清理资源...")
        del classifier
        torch.cuda.empty_cache()  # 清理GPU缓存
        
        # 获取清理后的显存
        after_cleanup_memory, after_cleanup_gpu = get_gpu_memory_usage()
        if after_cleanup_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_cleanup_gpu)])
            print(f"清理资源后: {after_cleanup_memory}MB ({gpu_info})")
            print(f"清理释放显存: {after_inference_memory - after_cleanup_memory}MB")
        
        print("\n" + "=" * 60)
        print("显存占用分析结果")
        print("=" * 60)
        
        print(f"初始显存: {initial_memory}MB")
        print(f"基础模块增加: {after_import_memory - initial_memory}MB")
        print(f"YOLOv5模块增加: {after_yolo_memory - after_import_memory}MB")
        print(f"配置加载增加: {after_config_memory - after_yolo_memory}MB")
        print(f"分类器创建增加: {after_classifier_memory - after_config_memory}MB")
        print(f"推理测试增加: {after_inference_memory - after_classifier_memory}MB")
        print(f"清理后释放: {after_inference_memory - after_cleanup_memory}MB")
        
        total_increase = after_classifier_memory - initial_memory
        print(f"\n分类器总显存占用: {total_increase}MB")
        
        if total_increase > 1000:
            print(f"⚠️  分类器显存占用较大: {total_increase}MB")
        elif total_increase > 100:
            print(f"📊 分类器显存占用中等: {total_increase}MB")
        else:
            print(f"✅ 分类器显存占用较小: {total_increase}MB")
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

def test_exception_reporter_memory():
    """测试异常上报器的显存占用"""
    print("\n" + "=" * 60)
    print("异常上报器显存占用测试")
    print("=" * 60)
    
    # 获取初始显存
    initial_memory, initial_gpu = get_gpu_memory_usage()
    if initial_memory is None:
        print("❌ 无法获取GPU显存信息")
        return
    
    gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(initial_gpu)])
    print(f"初始显存使用: {initial_memory}MB ({gpu_info})")
    
    try:
        print("\n1. 导入异常上报模块...")
        from rtg_common_package.exception_utils import ExceptionReporter
        from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
        
        # 获取导入异常上报模块后的显存
        after_import_memory, after_import_gpu = get_gpu_memory_usage()
        if after_import_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_import_gpu)])
            print(f"导入异常上报模块后: {after_import_memory}MB ({gpu_info})")
            print(f"异常上报模块显存增加: {after_import_memory - initial_memory}MB")
        
        print("\n2. 创建模拟节点...")
        import rclpy
        from rclpy.node import Node
        
        rclpy.init()
        
        class MockNode(Node):
            def __init__(self):
                super().__init__('mock_node')
        
        mock_node = MockNode()
        
        # 获取创建节点后的显存
        after_node_memory, after_node_gpu = get_gpu_memory_usage()
        if after_node_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_node_gpu)])
            print(f"创建模拟节点后: {after_node_memory}MB ({gpu_info})")
            print(f"模拟节点显存增加: {after_node_memory - after_import_memory}MB")
        
        print("\n3. 创建异常上报器...")
        from rtg_common_package.exception_utils import create_exception_reporter
        exception_reporter = create_exception_reporter(
            node=mock_node,
            topic="/test/RtgExceptionMsg"
        )
        
        # 获取创建异常上报器后的显存
        after_reporter_memory, after_reporter_gpu = get_gpu_memory_usage()
        if after_reporter_memory is not None:
            gpu_info = " + ".join([f"GPU{i}: {mem}MB" for i, mem in enumerate(after_reporter_gpu)])
            print(f"创建异常上报器后: {after_reporter_memory}MB ({gpu_info})")
            print(f"异常上报器显存增加: {after_reporter_memory - after_node_memory}MB")
        
        print("\n4. 注册设备...")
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
            print(f"设备注册显存增加: {after_register_memory - after_reporter_memory}MB")
        
        print("\n5. 清理资源...")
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
        print("异常上报器显存占用分析结果")
        print("=" * 60)
        
        total_increase = after_register_memory - initial_memory
        print(f"异常上报器总显存占用: {total_increase}MB")
        
        if total_increase > 1000:
            print(f"⚠️  异常上报器显存占用较大: {total_increase}MB")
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
    print("图像质量分类模型和异常上报器显存占用测试")
    print("此脚本将分别测试分类模型和异常上报器的显存占用")
    
    # 测试分类模型
    test_classifier_memory()
    
    # 等待一下
    time.sleep(2)
    
    # 测试异常上报器
    test_exception_reporter_memory()
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)

if __name__ == "__main__":
    main()
