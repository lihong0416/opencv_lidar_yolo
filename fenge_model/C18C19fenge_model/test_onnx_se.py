from ultralytics import YOLO
import cv2
from pathlib import Path
import time
import onnxruntime as ort

# ========== 配置区域 - 在这里修改参数 ==========

# ONNX 模型路径
MODEL_PATH = r"D:\zhenjue_pro\fenge_model\C18C19fenge_model\model\best_0508.onnx"

# 任务类型：'segment' 或 'detect'
# 你现在这份原始脚本是分割模型，所以默认用 'segment'
TASK = 'segment'

# 测试模式：'image' | 'batch' | 'video'
TEST_MODE = 'video'

# 输入源
# - 单张图片：'test_image.jpg'
# - 图片文件夹：'test_images/'
# - 视频文件：'test_video.mp4'
SOURCE_PATH = r"D:\zhenjue\20260508\655-大车防撞夜间测例\C19\C19_20260421_194400_20260421_194520.mp4"

# 输出目录
OUTPUT_DIR = r"D:\zhenjue_pro\fenge_model\C18C19fenge_model\output"

# 置信度阈值
CONF_THRESHOLD = 0.6
# 视频测试时是否显示窗口
SHOW_VIDEO = False

# 是否启用裁剪（False=使用原图，True=先裁剪再检测）
ENABLE_CROP = True

# 裁剪区域 (x1, y1, x2, y2) ，坐标基于原图
# C18: 700, 0, 2410, 1440
# bucaijian :700, 0, 2560, 1440
# C19: 150, 0, 1900, 1440
# bucaijian:0, 0, 1900, 1440
# C20: 250, 0, 1950, 1440
# bucaijian:0, 0, 1950, 1440
# C21: 680, 0, 2320, 1440
# bucaijian:680, 0, 2560, 1440
CROP_X1 = 0
CROP_Y1 = 0
CROP_X2 = 1900
CROP_Y2 = 1440
# ================================================

# ============================================


def inspect_onnx_model(model_path):
    """检查 ONNX 模型是否可以正常加载"""
    print("\n🔍 检查 ONNX 模型...")

    try:
        available = ort.get_available_providers()
        providers = []
        if 'CUDAExecutionProvider' in available:
            providers.append('CUDAExecutionProvider')
        providers.append('CPUExecutionProvider')

        session = ort.InferenceSession(str(model_path), providers=providers)

        print("✅ ONNX 模型加载成功")
        print(f"   Providers: {session.get_providers()}")

        inputs = session.get_inputs()
        outputs = session.get_outputs()

        print("\n📥 输入信息:")
        for i, inp in enumerate(inputs, 1):
            print(f"   输入{i}: name={inp.name}, shape={inp.shape}, type={inp.type}")

        print("\n📤 输出信息:")
        for i, out in enumerate(outputs, 1):
            print(f"   输出{i}: name={out.name}, shape={out.shape}, type={out.type}")

        return True

    except Exception as e:
        print(f"❌ ONNX 模型加载失败: {e}")
        return False


def crop_image(img):
    """
    根据全局裁剪参数裁剪图像。
    如果裁剪区域超出图像边界，会被自动裁剪到图像范围内。
    """
    h, w = img.shape[:2]
    x1 = max(0, min(CROP_X1, w))
    y1 = max(0, min(CROP_Y1, h))
    x2 = max(0, min(CROP_X2, w))
    y2 = max(0, min(CROP_Y2, h))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"裁剪区域无效: ({x1},{y1}) -> ({x2},{y2}), 图像尺寸: {w}x{h}")

    return img[y1:y2, x1:x2]


def get_num_boxes(result):
    return len(result.boxes) if result.boxes is not None else 0


def get_num_masks(result):
    return len(result.masks) if result.masks is not None else 0


def get_num_objects(result, task):
    if task == 'segment':
        return get_num_masks(result)
    return get_num_boxes(result)


def print_result_details(result, model):
    """打印目标详情"""
    if result.boxes is None or len(result.boxes) == 0:
        return

    print("\n   检测对象详情:")
    for i in range(len(result.boxes)):
        box = result.boxes[i]
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = model.names[cls_id]
        print(f"     对象{i + 1}: {class_name} ({conf:.2%})")


def test_single_image(model, image_path, output_dir, task):
    """测试单张图片"""
    print(f"\n📷 测试图片: {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        print("❌ 无法读取图片")
        return

    h, w = image.shape[:2]
    print(f"   原始尺寸: {w}x{h}")

    # 裁剪（如果启用）
    if ENABLE_CROP:
        image = crop_image(image)
        h_c, w_c = image.shape[:2]
        print(f"   裁剪后尺寸: {w_c}x{h_c}")

    start_time = time.time()
    results = model.predict(
        source=image,  # 直接传入裁剪后的图像数组
        conf=CONF_THRESHOLD,
        verbose=False
    )
    inference_time = (time.time() - start_time) * 1000

    result = results[0]

    num_boxes = get_num_boxes(result)
    num_masks = get_num_masks(result)
    num_objects = get_num_objects(result, task)

    print(f"   检测框: {num_boxes}")
    if task == 'segment':
        print(f"   分割掩码: {num_masks}")
    print(f"   目标数量: {num_objects}")
    print(f"   推理时间: {inference_time:.1f}ms")

    print_result_details(result, model)

    output_path = Path(output_dir) / f"{Path(image_path).stem}_result.jpg"
    result.save(str(output_path))
    print(f"\n   ✅ 保存到: {output_path}")

    return result


def test_batch_images(model, image_dir, output_dir, task):
    """批量测试图片"""
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(image_dir.glob(ext))
        image_files.extend(image_dir.glob(ext.upper()))

    image_files = sorted(image_files)

    if not image_files:
        print(f"❌ 未找到图片: {image_dir}")
        return

    print("\n📁 批量测试")
    print(f"   图片目录: {image_dir}")
    print(f"   图片数量: {len(image_files)}")
    print(f"   输出目录: {output_dir}")
    if ENABLE_CROP:
        print(f"   裁剪区域: ({CROP_X1},{CROP_Y1}) -> ({CROP_X2},{CROP_Y2})")
    print("=" * 70)

    total_time = 0
    total_detections = 0
    detection_details = {}

    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] {image_path.name}")

        img = cv2.imread(str(image_path))
        if img is None:
            print("   ❌ 读取失败")
            continue

        if ENABLE_CROP:
            img = crop_image(img)

        start_time = time.time()
        results = model.predict(
            source=img,
            conf=CONF_THRESHOLD,
            verbose=False
        )
        inference_time = (time.time() - start_time) * 1000

        result = results[0]
        num_objects = get_num_objects(result, task)

        print(f"  检测到: {num_objects} 个对象, 耗时: {inference_time:.1f}ms")

        if result.boxes is not None and len(result.boxes) > 0:
            for j in range(len(result.boxes)):
                box = result.boxes[j]
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id]
                detection_details[class_name] = detection_details.get(class_name, 0) + 1

        output_path = output_dir / f"{image_path.stem}_result.jpg"
        result.save(str(output_path))

        total_time += inference_time
        total_detections += num_objects

    print("\n" + "=" * 70)
    print("📊 批量测试汇总")
    print("=" * 70)
    print(f"总图片数: {len(image_files)}")
    print(f"总检测数: {total_detections}")
    print(f"平均检测数: {total_detections / len(image_files):.1f} 个/图")
    print(f"总耗时: {total_time:.1f}ms")
    print(f"平均耗时: {total_time / len(image_files):.1f}ms/图")
    print(f"处理速度: {1000 / (total_time / len(image_files)):.1f} FPS")

    if detection_details:
        print("\n各类别检测统计:")
        for class_name, count in sorted(detection_details.items(), key=lambda x: x[1], reverse=True):
            print(f"  {class_name}: {count} 个")

    print("=" * 70)


def test_video(model, video_path, output_dir, task):
    """测试视频"""
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n🎬 测试视频")
    print(f"   视频: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("❌ 无法打开视频")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"   原始分辨率: {width}x{height}")
    print(f"   帧率: {fps} FPS")
    print(f"   总帧数: {total_frames}")
    if ENABLE_CROP:
        print(f"   裁剪区域: ({CROP_X1},{CROP_Y1}) -> ({CROP_X2},{CROP_Y2})")
    print("=" * 70)

    # 输出视频的尺寸将在第一帧裁剪后确定，所以先不创建 VideoWriter
    out = None

    frame_count = 0
    total_time = 0
    total_detections = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 裁剪（如果启用）
            work_frame = frame.copy()
            if ENABLE_CROP:
                work_frame = crop_image(work_frame)

            start_time = time.time()
            results = model.predict(
                source=work_frame,
                conf=CONF_THRESHOLD,
                verbose=False
            )
            inference_time = (time.time() - start_time) * 1000

            result = results[0]
            num_objects = get_num_objects(result, task)

            vis_frame = result.plot()
            fps_disp = 1000 / inference_time if inference_time > 0 else float('inf')
            info_text = f"Frame: {frame_count} | Objects: {num_objects} | Time: {inference_time:.1f}ms | FPS: {fps_disp:.1f}"
            cv2.putText(vis_frame, info_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 若未创建 VideoWriter，则根据当前帧尺寸创建
            if out is None:
                out_h, out_w = vis_frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_path = output_dir / f"{video_path.stem}_result.mp4"
                out = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))

            out.write(vis_frame)

            if SHOW_VIDEO:
                cv2.imshow('YOLO ONNX Test', vis_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⚠️ 用户中断")
                    break

            total_time += inference_time
            total_detections += num_objects
            frame_count += 1

            if frame_count % 50 == 0:
                progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                avg_fps = 1000 / (total_time / frame_count)
                print(f"  进度: {frame_count}/{total_frames} ({progress:.1f}%) | 平均FPS: {avg_fps:.1f}")

    except KeyboardInterrupt:
        print("\n⚠️ 用户中断")

    finally:
        cap.release()
        if out is not None:
            out.release()
        if SHOW_VIDEO:
            cv2.destroyAllWindows()

    if frame_count == 0:
        print("❌ 视频未读取到任何帧")
        return

    print("\n" + "=" * 70)
    print("📊 视频测试汇总")
    print("=" * 70)
    print(f"处理帧数: {frame_count}")
    print(f"总检测数: {total_detections}")
    print(f"平均检测数: {total_detections / frame_count:.1f} 个/帧")
    print(f"总耗时: {total_time:.1f}ms")
    print(f"平均耗时: {total_time / frame_count:.1f}ms/帧")
    print(f"处理速度: {1000 / (total_time / frame_count):.1f} FPS")
    print(f"结果保存到: {out_path if out is not None else '未生成'}")
    print("=" * 70)


def main():
    print("=" * 70)
    print("🚀 YOLO ONNX 模型测试")
    print("=" * 70)
    print(f"模型路径: {MODEL_PATH}")
    print(f"任务类型: {TASK}")
    print(f"测试模式: {TEST_MODE}")
    print(f"输入源: {SOURCE_PATH}")
    print(f"置信度阈值: {CONF_THRESHOLD}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"裁剪启用: {ENABLE_CROP}")
    if ENABLE_CROP:
        print(f"裁剪区域: ({CROP_X1},{CROP_Y1}) -> ({CROP_X2},{CROP_Y2})")
    print("=" * 70)

    if not Path(MODEL_PATH).exists():
        print(f"\n❌ 模型文件不存在: {MODEL_PATH}")
        print("请检查路径是否正确！")
        return

    if not Path(SOURCE_PATH).exists():
        print(f"\n❌ 输入源不存在: {SOURCE_PATH}")
        print("请检查路径是否正确！")
        return

    ok = inspect_onnx_model(MODEL_PATH)
    if not ok:
        print("\n❌ ONNX 文件本身加载失败，说明转换大概率有问题。")
        return

    print("\n📦 加载 Ultralytics ONNX 模型...")
    try:
        model = YOLO(MODEL_PATH, task=TASK)
        print("✅ 模型加载成功")
        print(f"   类别: {model.names}")
    except Exception as e:
        print(f"❌ Ultralytics 加载 ONNX 模型失败: {e}")
        return

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        if TEST_MODE == 'image':
            test_single_image(model, SOURCE_PATH, output_dir, TASK)
        elif TEST_MODE == 'batch':
            test_batch_images(model, SOURCE_PATH, output_dir, TASK)
        elif TEST_MODE == 'video':
            test_video(model, SOURCE_PATH, output_dir, TASK)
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