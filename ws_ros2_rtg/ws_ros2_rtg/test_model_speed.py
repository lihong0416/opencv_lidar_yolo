#!/usr/bin/env python3
"""
测试防压导板检测模型的速度
用于确定性能瓶颈是模型本身还是视频处理
"""

import cv2
import time
import numpy as np
import os
from pathlib import Path

# 添加算法包路径
import sys
sys.path.append('/home/dnt/ws_ros2_rtg/src/algorithms_package')

from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
from algorithms_package.configs import config_det_fya_daoban

# 校正函数
def get_camera_info(camera):
    # T652/653
    camera_dict = {
            'C22': {
                'matrix': np.array([[2.36887290e+03, 0.00000000e+00, 1.88868427e+03],
                                    [0.00000000e+00, 2.36961677e+03, 1.05215911e+03],
                                    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]], dtype=np.float32),
                'dist_coeffs': np.array([[-0.32, 0.08, 0, 0, 0]], dtype=np.float32)
            }}
    return camera_dict[camera]['matrix'], camera_dict[camera]['dist_coeffs']

def rectify_C22(img, camera_matrix, dist_coeffs):
    h, w = img.shape[:2]
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), alpha=1, centerPrincipalPoint=True)
    undistorted = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_camera_matrix)
    return undistorted[335:1860, 200:3730]

# 初始化相机参数
camera_matrix, dist_coeffs = get_camera_info('C22')

def test_model_speed():
    """测试模型检测速度"""
    print("=== 防压导板检测模型速度测试 ===")
    
    # 初始化检测器
    print("正在初始化检测器...")
    detector = YOLOv5Detector.from_config(config_det_fya_daoban)
    print("检测器初始化完成")
    
    # 创建测试图像
    print("创建测试图像...")
    test_images = []
    
    # 创建不同尺寸的测试图像
    sizes = [(640, 640), (1280, 720), (1920, 1080), (2560, 1440)]
    for i, (w, h) in enumerate(sizes):
        # 创建随机图像
        img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        test_images.append(img)
        print(f"创建测试图像 {i+1}: {w}x{h}")
    
    # 测试单次推理速度
    print("\n=== 单次推理速度测试 ===")
    for i, img in enumerate(test_images):
        h, w = img.shape[:2]
        print(f"\n测试图像 {i+1} ({w}x{h}):")
        
        # 预热
        for _ in range(3):
            _ = detector.infer([img])
        
        # 正式测试
        times = []
        for j in range(10):
            start_time = time.time()
            results = detector.infer([img])
            end_time = time.time()
            
            inference_time = (end_time - start_time) * 1000  # 转换为毫秒
            times.append(inference_time)
            
            detected_count = len(results[0]) if results and results[0] else 0
            print(f"  推理 {j+1}: {inference_time:.1f}ms, 检测到{detected_count}个目标")
        
        # 统计结果
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        fps = 1000 / avg_time
        
        print(f"  平均耗时: {avg_time:.1f}ms")
        print(f"  最快耗时: {min_time:.1f}ms")
        print(f"  最慢耗时: {max_time:.1f}ms")
        print(f"  理论FPS: {fps:.1f}")
    
    # 测试批量推理速度
    print("\n=== 批量推理速度测试 ===")
    batch_sizes = [1, 2, 4, 8]
    
    for batch_size in batch_sizes:
        print(f"\n批量大小: {batch_size}")
        batch_images = test_images[0:batch_size]  # 使用第一个测试图像
        
        # 预热
        for _ in range(2):
            _ = detector.infer(batch_images)
        
        # 正式测试
        times = []
        for j in range(5):
            start_time = time.time()
            results = detector.infer(batch_images)
            end_time = time.time()
            
            inference_time = (end_time - start_time) * 1000
            times.append(inference_time)
            
            total_detected = sum(len(r) if r else 0 for r in results)
            print(f"  批量推理 {j+1}: {inference_time:.1f}ms, 总计检测到{total_detected}个目标")
        
        avg_time = sum(times) / len(times)
        per_image_time = avg_time / batch_size
        fps = 1000 / per_image_time
        
        print(f"  平均耗时: {avg_time:.1f}ms (每张{per_image_time:.1f}ms)")
        print(f"  理论FPS: {fps:.1f}")

def test_video_performance(video_path, video_name, use_rectify=False):
    """测试单个视频的性能"""
    print(f"\n=== {video_name} 视频测试 ===")
    
    if not os.path.exists(video_path):
        print(f"视频文件不存在: {video_path}")
        return None
    
    print(f"视频路径: {video_path}")
    
    # 初始化检测器
    detector = YOLOv5Detector.from_config(config_det_fya_daoban)
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("无法打开视频文件")
        return None
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"视频信息: {width}x{height}, {fps:.1f}fps, {total_frames}帧, {duration:.1f}秒")
    
    # 测试前500帧
    test_frames = min(500, total_frames)
    print(f"测试前{test_frames}帧...")
    print(f"校正设置: {'启用' if use_rectify else '禁用'}")
    
    # 性能统计
    read_times = []
    inference_times = []
    total_times = []
    detection_counts = []
    
    frame_count = 0
    start_time = time.time()
    
    while frame_count < test_frames:
        # 测试视频读取时间
        read_start = time.time()
        ret, frame = cap.read()
        read_end = time.time()
        
        if not ret:
            break
        
        frame_count += 1
        read_time = (read_end - read_start) * 1000
        read_times.append(read_time)
        
        # 每5帧测试一次推理
        if frame_count % 5 == 0:
            # 图像校正处理
            if use_rectify:
                rectify_start = time.time()
                # 直接使用校正函数
                processed_frame = rectify_C22(frame, camera_matrix, dist_coeffs)
                rectify_time = (time.time() - rectify_start) * 1000
            else:
                processed_frame = frame
                rectify_time = 0
            
            # 测试推理时间
            infer_start = time.time()
            results = detector.infer([processed_frame])
            infer_end = time.time()
            
            inference_time = (infer_end - infer_start) * 1000
            inference_times.append(inference_time)
            
            detected_count = len(results[0]) if results and results[0] else 0
            detection_counts.append(detected_count)
            
            total_time = read_time + rectify_time + inference_time
            total_times.append(total_time)
            
            if frame_count % 100 == 0:  # 每100帧输出一次
                rectify_info = f", 校正={rectify_time:.1f}ms" if use_rectify else ""
                print(f"帧 {frame_count}: 读取={read_time:.1f}ms{rectify_info}, 推理={inference_time:.1f}ms, 总计={total_time:.1f}ms, 检测={detected_count}个")
    
    cap.release()
    total_test_time = time.time() - start_time
    
    # 计算统计结果
    if read_times and inference_times:
        avg_read = sum(read_times) / len(read_times)
        avg_inference = sum(inference_times) / len(inference_times)
        avg_total = sum(total_times) / len(total_times)
        
        min_inference = min(inference_times)
        max_inference = max(inference_times)
        
        avg_detection = sum(detection_counts) / len(detection_counts) if detection_counts else 0
        
        theoretical_fps = 1000 / avg_inference if avg_inference > 0 else 0
        actual_fps = frame_count / total_test_time if total_test_time > 0 else 0
        
        print(f"\n{video_name} 测试结果:")
        print(f"  测试帧数: {frame_count}")
        print(f"  总测试时间: {total_test_time:.1f}秒")
        print(f"  实际FPS: {actual_fps:.1f}")
        print(f"  平均读取时间: {avg_read:.1f}ms")
        print(f"  平均推理时间: {avg_inference:.1f}ms")
        print(f"  最快推理时间: {min_inference:.1f}ms")
        print(f"  最慢推理时间: {max_inference:.1f}ms")
        print(f"  理论推理FPS: {theoretical_fps:.1f}")
        print(f"  平均检测目标数: {avg_detection:.1f}")
        
        return {
            'video_name': video_name,
            'frame_count': frame_count,
            'total_test_time': total_test_time,
            'actual_fps': actual_fps,
            'avg_read_time': avg_read,
            'avg_inference_time': avg_inference,
            'min_inference_time': min_inference,
            'max_inference_time': max_inference,
            'theoretical_fps': theoretical_fps,
            'avg_detection_count': avg_detection
        }
    
    return None

def test_with_real_video():
    """使用真实视频测试"""
    print("\n=== 真实视频性能测试 ===")
    
    # 测试4K视频，对比校正和不校正的性能
    video_tests = [
        ("/home/dnt/ws_ros2_rtg/debug_img_save/10-02/20尺后箱/C22_20250925_182120_20250925_182535_4K.mp4", "C22_4K_NoRectify", False),
        ("/home/dnt/ws_ros2_rtg/debug_img_save/10-02/20尺后箱/C22_20250925_182120_20250925_182535_4K.mp4", "C22_4K_WithRectify", True)
    ]
    
    results = []
    
    for video_path, video_name, use_rectify in video_tests:
        result = test_video_performance(video_path, video_name, use_rectify)
        if result:
            results.append(result)
    
    # 输出对比报告
    if len(results) >= 2:
        print(f"\n{'='*60}")
        print("视频性能对比报告")
        print(f"{'='*60}")
        
        print(f"{'指标':<20} {'无校正':<15} {'有校正':<15} {'差异':<15}")
        print("-" * 65)
        
        for key in ['actual_fps', 'avg_inference_time', 'theoretical_fps', 'avg_detection_count']:
            no_rectify_val = results[0][key]
            with_rectify_val = results[1][key]
            diff = with_rectify_val - no_rectify_val
            diff_pct = (diff / no_rectify_val * 100) if no_rectify_val != 0 else 0
            
            print(f"{key:<20} {no_rectify_val:<15.1f} {with_rectify_val:<15.1f} {diff:+.1f}({diff_pct:+.1f}%)")
        
        print(f"\n总结:")
        if results[0]['avg_inference_time'] < results[1]['avg_inference_time']:
            print(f"- 无校正推理更快 ({results[0]['avg_inference_time']:.1f}ms vs {results[1]['avg_inference_time']:.1f}ms)")
        else:
            print(f"- 有校正推理更快 ({results[1]['avg_inference_time']:.1f}ms vs {results[0]['avg_inference_time']:.1f}ms)")
        
        if results[0]['actual_fps'] > results[1]['actual_fps']:
            print(f"- 无校正实际FPS更高 ({results[0]['actual_fps']:.1f} vs {results[1]['actual_fps']:.1f})")
        else:
            print(f"- 有校正实际FPS更高 ({results[1]['actual_fps']:.1f} vs {results[0]['actual_fps']:.1f})")
        
        print(f"- 校正对检测目标数量的影响: {abs(results[0]['avg_detection_count'] - results[1]['avg_detection_count']):.1f}")

def test_with_real_image():
    """使用真实图像测试"""
    print("\n=== 真实图像测试 ===")
    
    # 查找测试图像
    image_paths = [
        "/home/dnt/ws_ros2_rtg/debug_img_save/side_safety/38_side_safety.jpg",
        "/home/dnt/ws_ros2_rtg/debug_img_save/side_safety/faydb/"
    ]
    
    test_images = []
    
    # 从debug目录加载图像
    for path in image_paths:
        if os.path.isfile(path) and path.endswith('.jpg'):
            img = cv2.imread(path)
            if img is not None:
                test_images.append(img)
                h, w = img.shape[:2]
                print(f"加载图像: {path} ({w}x{h})")
        elif os.path.isdir(path):
            for file in os.listdir(path):
                if file.endswith('.jpg'):
                    img_path = os.path.join(path, file)
                    img = cv2.imread(img_path)
                    if img is not None:
                        test_images.append(img)
                        h, w = img.shape[:2]
                        print(f"加载图像: {file} ({w}x{h})")
                        if len(test_images) >= 5:  # 最多加载5张
                            break
    
    if not test_images:
        print("未找到测试图像，跳过真实图像测试")
        return
    
    # 初始化检测器
    detector = YOLOv5Detector.from_config(config_det_fya_daoban)
    
    print(f"使用{len(test_images)}张真实图像进行测试...")
    
    times = []
    for i, img in enumerate(test_images):
        h, w = img.shape[:2]
        print(f"\n测试图像 {i+1} ({w}x{h}):")
        
        # 预热
        for _ in range(2):
            _ = detector.infer([img])
        
        # 正式测试
        img_times = []
        for j in range(5):
            start_time = time.time()
            results = detector.infer([img])
            end_time = time.time()
            
            inference_time = (end_time - start_time) * 1000
            img_times.append(inference_time)
            
            detected_count = len(results[0]) if results and results[0] else 0
            print(f"  推理 {j+1}: {inference_time:.1f}ms, 检测到{detected_count}个目标")
        
        avg_time = sum(img_times) / len(img_times)
        times.append(avg_time)
        print(f"  平均耗时: {avg_time:.1f}ms")
    
    if times:
        overall_avg = sum(times) / len(times)
        overall_fps = 1000 / overall_avg
        print(f"\n真实图像测试结果:")
        print(f"  总体平均耗时: {overall_avg:.1f}ms")
        print(f"  总体理论FPS: {overall_fps:.1f}")

if __name__ == "__main__":
    try:
        print("=== 防压导板检测模型视频性能测试 ===")
        print("测试视频: C19.mp4 和 C22.mp4")
        print("=" * 60)
        
        # 只测试真实视频
        test_with_real_video()
        
        print("\n=== 测试完成 ===")
        print("通过对比两个视频的性能，可以确定:")
        print("1. 视频解码是否影响性能")
        print("2. 不同分辨率视频的处理差异")
        print("3. 检测目标数量对性能的影响")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
