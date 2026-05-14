#!/usr/bin/env python3
"""
YOLO11 分割模型测试脚本
直接修改配置后运行即可
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import time

# ========== 配置区域 - 在这里修改参数 ==========

# 模型权重路径
WEIGHTS_PATH = r"D:\zhenjue_pro\fenge_model\C22C23fenge_model\gantry_side_truck_seg_v11s.pt"

# 测试模式：'image' | 'batch' | 'video'
TEST_MODE = 'video'  # 修改为 'batch' 或 'video' 以测试批量图片或视频

# 输入源
# - 单张图片：'test_image.jpg'
# - 图片文件夹：'test_images/'
# - 视频文件：'test_video.mp4'
SOURCE_PATH = r"D:\zhenjue_pro\fenge_model\C22C23fenge_model\C22_20260417_160800_20260417_160900.mp4"
# 输出目录
OUTPUT_DIR = r"D:\zhenjue_pro\fenge_model\C22C23fenge_model\output"

# 置信度阈值
CONF_THRESHOLD = 0.6

# 视频测试时是否显示窗口
SHOW_VIDEO = False


# ============================================


def test_single_image(model, image_path, output_dir):
    """测试单张图片"""
    print(f"\n📷 测试图片: {image_path}")

    # 读取图片
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"❌ 无法读取图片")
        return

    h, w = image.shape[:2]
    print(f"   尺寸: {w}x{h}")

    # 推理
    start_time = time.time()
    results = model.predict(
        source=str(image_path),
        conf=CONF_THRESHOLD,
        verbose=False
    )
    inference_time = (time.time() - start_time) * 1000

    result = results[0]

    # 统计
    num_boxes = len(result.boxes) if hasattr(result, 'boxes') and result.boxes else 0
    num_masks = len(result.masks) if hasattr(result, 'masks') and result.masks else 0

    print(f"   检测框: {num_boxes}")
    print(f"   分割掩码: {num_masks}")
    print(f"   推理时间: {inference_time:.1f}ms")

    # 显示详细信息
    if num_masks > 0:
        print(f"\n   检测对象详情:")
        for i in range(num_masks):
            box = result.boxes[i]
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls_id]

            print(f"     对象{i + 1}: {class_name} ({conf:.2%})")

    # 保存结果
    output_path = Path(output_dir) / f"{Path(image_path).stem}_result.jpg"
    result.save(str(output_path))
    print(f"\n   ✅ 保存到: {output_path}")

    return result


def test_batch_images(model, image_dir, output_dir):
    """批量测试图片"""
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 获取所有图片
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(image_dir.glob(ext))
        image_files.extend(image_dir.glob(ext.upper()))

    if not image_files:
        print(f"❌ 未找到图片: {image_dir}")
        return

    print(f"\n📁 批量测试")
    print(f"   图片目录: {image_dir}")
    print(f"   图片数量: {len(image_files)}")
    print(f"   输出目录: {output_dir}")
    print("=" * 70)

    # 统计信息
    total_time = 0
    total_detections = 0
    detection_details = {}

    # 逐张测试
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] {image_path.name}")

        # 推理
        start_time = time.time()
        results = model.predict(
            source=str(image_path),
            conf=CONF_THRESHOLD,
            verbose=False
        )
        inference_time = (time.time() - start_time) * 1000

        result = results[0]
        num_masks = len(result.masks) if hasattr(result, 'masks') and result.masks else 0

        print(f"  检测到: {num_masks} 个对象, 耗时: {inference_time:.1f}ms")

        # 统计类别
        if num_masks > 0:
            for j in range(num_masks):
                box = result.boxes[j]
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id]
                detection_details[class_name] = detection_details.get(class_name, 0) + 1

        # 保存结果
        output_path = output_dir / f"{image_path.stem}_result.jpg"
        result.save(str(output_path))

        # 统计
        total_time += inference_time
        total_detections += num_masks

    # 汇总
    print("\n" + "=" * 70)
    print("📊 批量测试汇总")
    print("=" * 70)
    print(f"总图片数: {len(image_files)}")
    print(f"总检测数: {total_detections}")
    print(f"平均检测数: {total_detections / len(image_files):.1f} 个/图")
    print(f"总耗时: {total_time:.1f}ms")
    print(f"平均耗时: {total_time / len(image_files):.1f}ms/图")
    print(f"处理速度: {1000 / (total_time / len(image_files)):.1f} FPS")

    # 类别统计
    if detection_details:
        print(f"\n各类别检测统计:")
        for class_name, count in sorted(detection_details.items(), key=lambda x: x[1], reverse=True):
            print(f"  {class_name}: {count} 个")

    print("=" * 70)


def test_video(model, video_path, output_dir):
    """测试视频"""
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🎬 测试视频")
    print(f"   视频: {video_path}")

    # 打开视频
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ 无法打开视频")
        return

    # 视频信息
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"   分辨率: {width}x{height}")
    print(f"   帧率: {fps} FPS")
    print(f"   总帧数: {total_frames}")
    print("=" * 70)

    # 输出视频
    output_path = output_dir / f"{video_path.stem}_result.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    # 统计
    frame_count = 0
    total_time = 0
    total_detections = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 推理
            start_time = time.time()
            results = model.predict(
                source=frame,
                conf=CONF_THRESHOLD,
                verbose=False
            )
            inference_time = (time.time() - start_time) * 1000

            result = results[0]
            num_masks = len(result.masks) if hasattr(result, 'masks') and result.masks else 0

            # 绘制结果
            vis_frame = result.plot()
            safe_time = max(inference_time, 1e-6)
            # 添加信息
            info_text = f"Frame: {frame_count} | Objects: {num_masks} | Time: {inference_time:.1f}ms | FPS: {1000 / safe_time:.1f}"
            cv2.putText(vis_frame, info_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 写入视频
            out.write(vis_frame)

            # 显示（可选）
            if SHOW_VIDEO:
                cv2.imshow('YOLO11 Segmentation', vis_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⚠️ 用户中断")
                    break

            # 统计
            total_time += inference_time
            total_detections += num_masks
            frame_count += 1

            # 进度
            if frame_count % 50 == 0:
                progress = (frame_count / total_frames) * 100
                avg_fps = 1000 / (total_time / frame_count)
                print(f"  进度: {frame_count}/{total_frames} ({progress:.1f}%) | 平均FPS: {avg_fps:.1f}")

    except KeyboardInterrupt:
        print("\n⚠️ 用户中断")

    finally:
        cap.release()
        out.release()
        if SHOW_VIDEO:
            cv2.destroyAllWindows()

    # 汇总
    print("\n" + "=" * 70)
    print("📊 视频测试汇总")
    print("=" * 70)
    print(f"处理帧数: {frame_count}")
    print(f"总检测数: {total_detections}")
    print(f"平均检测数: {total_detections / frame_count:.1f} 个/帧")
    print(f"总耗时: {total_time:.1f}ms")
    print(f"平均耗时: {total_time / frame_count:.1f}ms/帧")
    print(f"处理速度: {1000 / (total_time / frame_count):.1f} FPS")
    print(f"结果保存到: {output_path}")
    print("=" * 70)


def main():
    """主函数"""
    print("=" * 70)
    print("🚀 YOLO11 分割模型测试")
    print("=" * 70)
    print(f"模型权重: {WEIGHTS_PATH}")
    print(f"测试模式: {TEST_MODE}")
    print(f"输入源: {SOURCE_PATH}")
    print(f"置信度阈值: {CONF_THRESHOLD}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 70)

    # 检查文件是否存在
    if not Path(WEIGHTS_PATH).exists():
        print(f"\n❌ 模型权重不存在: {WEIGHTS_PATH}")
        print("请检查路径是否正确！")
        return

    if not Path(SOURCE_PATH).exists():
        print(f"\n❌ 输入源不存在: {SOURCE_PATH}")
        print("请检查路径是否正确！")
        return

    # 加载模型
    print("\n📦 加载模型...")
    try:
        model = YOLO(WEIGHTS_PATH)
        print("✅ 模型加载成功")
        print(f"   类别: {model.names}")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 创建输出目录
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 执行测试
    try:
        if TEST_MODE == 'image':
            test_single_image(model, SOURCE_PATH, output_dir)

        elif TEST_MODE == 'batch':
            test_batch_images(model, SOURCE_PATH, output_dir)

        elif TEST_MODE == 'video':
            test_video(model, SOURCE_PATH, output_dir)

        else:
            print(f"❌ 未知的测试模式: {TEST_MODE}")
            print("   请设置为: 'image', 'batch', 或 'video'")
            return

        print("\n✅ 测试完成！")
        print(f"结果保存在: {output_dir}")

    except Exception as e:
        print(f"\n❌ 测试过程出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()