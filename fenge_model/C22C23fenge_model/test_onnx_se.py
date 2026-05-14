#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
YOLO11 分割模型测试脚本（增加 C22 / C23 畸变矫正）
直接修改配置后运行即可
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import time


# ========== 配置区域 - 在这里修改参数 ==========

# 模型权重路径
WEIGHTS_PATH = r"D:\zhenjue_pro\fenge_model\C22C23fenge_model\model\best_0509.onnx"

# 测试模式：'image' | 'batch' | 'video'
TEST_MODE = 'video'   # 'image' / 'batch' / 'video'

# 输入源
SOURCE_PATH = r"D:\zhenjue\C22C23\C23_20260508_152850_20260508_152950.dav"

# 输出目录
OUTPUT_DIR = r"D:\zhenjue_pro\fenge_model\C22C23fenge_model\output"

# 置信度阈值
CONF_THRESHOLD = 0.6

# 视频测试时是否显示窗口
SHOW_VIDEO = False

# ================= 新增：矫正配置 =================
ENABLE_RECTIFY = False

# 652 / 653 / 654 / 655
RTG_CODE = "655"

# 38 -> C22, 39 -> C23
CAMERA_ID = 39

# ============================================


# =========================================================
# 相机参数（按你压缩包里的 camera_config 对齐）
# =========================================================
CAMERA_PARAMS = {
    "652": {
        38: {
            "camera": "C22",
            "matrix": np.array([
                [2.36887290e+03, 0.00000000e+00, 1.88868427e+03],
                [0.00000000e+00, 2.36961677e+03, 1.05215911e+03],
                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
            ], dtype=np.float32),
            "dist_coeffs": np.array([[-0.32, 0.08, 0, 0, 0]], dtype=np.float32),
        },
        39: {
            "camera": "C23",
            "matrix": np.array([
                [1.58169705e+03, 0.00000000e+00, 1.29476678e+03],
                [0.00000000e+00, 1.58259837e+03, 7.41008149e+02],
                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
            ], dtype=np.float32),
            "dist_coeffs": np.array([[-3.75064853e-01, 1.58208971e-01, -3.67979631e-04, -4.06258302e-04, -3.56393210e-02]], dtype=np.float32),
        }
    },

    "653": {
        38: {
            "camera": "C22",
            "matrix": np.array([
                [2.36887290e+03, 0.00000000e+00, 1.88868427e+03],
                [0.00000000e+00, 2.36961677e+03, 1.05215911e+03],
                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
            ], dtype=np.float32),
            "dist_coeffs": np.array([[-0.32, 0.08, 0, 0, 0]], dtype=np.float32),
        },
        39: {
            "camera": "C23",
            "matrix": np.array([
                [1.58169705e+03, 0.00000000e+00, 1.29476678e+03],
                [0.00000000e+00, 1.58259837e+03, 7.41008149e+02],
                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
            ], dtype=np.float32),
            "dist_coeffs": np.array([[-3.75064853e-01, 1.58208971e-01, -3.67979631e-04, -4.06258302e-04, -3.56393210e-02]], dtype=np.float32),
        }
    },

    "654": {
        38: {
            "camera": "C22",
            "matrix": np.array([
                [2.34454010e+03, 0.00000000e+00, 1.92331789e+03],
                [0.00000000e+00, 2.34449802e+03, 1.03658387e+03],
                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
            ], dtype=np.float32),
            "dist_coeffs": np.array([[-0.32, 0.08, 0, 0, 0]], dtype=np.float32),
        },
        39: {
            "camera": "C23",
            "matrix": np.array([
                [1.56635578e+03, 0.00000000e+00, 1.26916659e+03],
                [0.00000000e+00, 1.56870800e+03, 7.31573276e+02],
                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
            ], dtype=np.float32),
            "dist_coeffs": np.array([[-3.68561334e-01, 1.49024853e-01, -2.91399535e-04, -2.05604660e-04, -3.21662318e-02]], dtype=np.float32),
        }
    },

    "655": {
        38: {
            "camera": "C22",
            "matrix": np.array([
                [2.34454010e+03, 0.00000000e+00, 1.92331789e+03],
                [0.00000000e+00, 2.34449802e+03, 1.03658387e+03],
                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
            ], dtype=np.float32),
            "dist_coeffs": np.array([[-0.32, 0.08, 0, 0, 0]], dtype=np.float32),
        },
        39: {
            "camera": "C23",
            "matrix": np.array([
                [1.56265751e+03, 0.00000000e+00, 1.26184941e+03],
                [0.00000000e+00, 1.56325333e+03, 7.37172672e+02],
                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
            ], dtype=np.float32),
            "dist_coeffs": np.array([[-3.75988509e-01, 1.58865425e-01, -2.50223856e-04, 5.66546514e-04, -3.64380771e-02]], dtype=np.float32),
        }
    },
}


def get_camera_params(rtg_code, camera_id):
    if rtg_code not in CAMERA_PARAMS:
        raise ValueError(f"未知 RTG_CODE: {rtg_code}，请使用 652/653/654/655")
    if camera_id not in CAMERA_PARAMS[rtg_code]:
        raise ValueError(f"RTG {rtg_code} 下没有 CAMERA_ID={camera_id}，当前只支持 38(C22)、39(C23)")
    return CAMERA_PARAMS[rtg_code][camera_id]


def rectify_image(img, rtg_code, camera_id):
    """
    按压缩包里的逻辑做畸变矫正：
    - C22(38): getOptimalNewCameraMatrix + undistort + 固定裁剪 [335:1860, 200:3730]
    - C23(39): 直接 undistort
    """
    if not ENABLE_RECTIFY:
        return img

    cam_info = get_camera_params(rtg_code, camera_id)
    cam_matrix = cam_info["matrix"]
    dist_coeffs = cam_info["dist_coeffs"]

    h, w = img.shape[:2]

    if camera_id == 38:   # C22
        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
            cam_matrix, dist_coeffs, (w, h), alpha=1, centerPrincipalPoint=True
        )
        undistorted = cv2.undistort(img, cam_matrix, dist_coeffs, None, new_camera_matrix)

        # 和你压缩包里现成程序保持一致
        y1, y2 = 335, 1860
        x1, x2 = 200, 3730

        y1 = max(0, min(y1, undistorted.shape[0]))
        y2 = max(0, min(y2, undistorted.shape[0]))
        x1 = max(0, min(x1, undistorted.shape[1]))
        x2 = max(0, min(x2, undistorted.shape[1]))

        if x2 <= x1 or y2 <= y1:
            return undistorted

        return undistorted[y1:y2, x1:x2]

    elif camera_id == 39:  # C23
        undistorted = cv2.undistort(img, cam_matrix, dist_coeffs)
        return undistorted

    else:
        return img


def annotate_frame_info(frame, text_lines, color=(0, 255, 0)):
    y = 30
    for line in text_lines:
        cv2.putText(
            frame, line, (10, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )
        y += 30
    return frame


def get_safe_names_dict(model):
    if isinstance(model.names, dict):
        safe_names = {}
        for k, v in model.names.items():
            try:
                safe_names[int(k)] = str(v)
            except Exception:
                pass
        return safe_names
    elif isinstance(model.names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(model.names)}
    else:
        return {}


def get_safe_class_name(model, cls_id):
    safe_names = get_safe_names_dict(model)
    cls_id = int(cls_id)
    return safe_names.get(cls_id, f"unknown_{cls_id}")


def patch_result_names(result, model):
    """
    给 result.names 打补丁，避免 result.plot() 因为类别号异常而崩掉
    """
    safe_names = get_safe_names_dict(model)

    if hasattr(result, "boxes") and result.boxes is not None and len(result.boxes) > 0:
        if hasattr(result.boxes, "cls") and result.boxes.cls is not None:
            cls_ids = result.boxes.cls.detach().cpu().numpy().astype(int).tolist()
            for cid in set(cls_ids):
                if cid not in safe_names:
                    safe_names[cid] = f"unknown_{cid}"

    result.names = safe_names
    return safe_names


def draw_manual_fallback(result, model):
    """
    如果 result.plot() 仍然异常，则手动画一个兜底可视化
    """
    if hasattr(result, "orig_img") and result.orig_img is not None:
        canvas = result.orig_img.copy()
    else:
        raise RuntimeError("result.plot() 失败，且没有 orig_img 可用于兜底绘图")

    safe_names = patch_result_names(result, model)

    # 先画 mask（如果有）
    if hasattr(result, "masks") and result.masks is not None and hasattr(result.masks, "data"):
        try:
            masks = result.masks.data.detach().cpu().numpy()
            overlay = canvas.copy()

            for mask in masks:
                if mask.ndim != 2:
                    continue

                if mask.shape[0] != canvas.shape[0] or mask.shape[1] != canvas.shape[1]:
                    mask = cv2.resize(
                        mask.astype(np.float32),
                        (canvas.shape[1], canvas.shape[0]),
                        interpolation=cv2.INTER_NEAREST
                    )

                mask_bin = mask > 0.5
                overlay[mask_bin] = (0, 255, 0)

            canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
        except Exception:
            pass

    # 再画框和文字
    if hasattr(result, "boxes") and result.boxes is not None and len(result.boxes) > 0:
        boxes_xyxy = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy() if hasattr(result.boxes, "conf") and result.boxes.conf is not None else np.zeros((len(boxes_xyxy),), dtype=np.float32)
        clss = result.boxes.cls.detach().cpu().numpy().astype(int) if hasattr(result.boxes, "cls") and result.boxes.cls is not None else np.full((len(boxes_xyxy),), -1, dtype=np.int32)

        for box, conf, cls_id in zip(boxes_xyxy, confs, clss):
            x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
            cls_name = safe_names.get(int(cls_id), f"unknown_{int(cls_id)}")

            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)

            text = f"{cls_name} {float(conf):.2f}"
            tx = max(0, x1)
            ty = max(25, y1 - 8)
            cv2.putText(canvas, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return canvas


def safe_plot_result(result, model):
    """
    安全绘图：
    1) 先修补 result.names
    2) 尝试使用官方 result.plot()
    3) 如果仍失败，使用手工兜底绘图
    """
    patch_result_names(result, model)

    try:
        return result.plot()
    except Exception as e:
        print(f"⚠️ result.plot() 失败，切换到兜底绘图: {e}")
        return draw_manual_fallback(result, model)


def infer_on_image_array(model, image):
    """
    对已经读入内存、并且可能已做矫正的图像进行推理
    """
    start_time = time.time()
    results = model.predict(
        source=image,
        conf=CONF_THRESHOLD,
        verbose=False
    )
    inference_time = (time.time() - start_time) * 1000

    if not results:
        raise RuntimeError("模型未返回任何推理结果")

    result = results[0]
    patch_result_names(result, model)

    return result, inference_time


def get_num_boxes(result):
    if hasattr(result, 'boxes') and result.boxes is not None:
        return len(result.boxes)
    return 0


def get_num_masks(result):
    if hasattr(result, 'masks') and result.masks is not None:
        return len(result.masks)
    return 0


def print_unique_classes_if_needed(result):
    if hasattr(result, 'boxes') and result.boxes is not None and len(result.boxes) > 0:
        if hasattr(result.boxes, 'cls') and result.boxes.cls is not None:
            cls_list = np.unique(result.boxes.cls.detach().cpu().numpy()).astype(int).tolist()
            print(f"   unique cls: {cls_list}")


def test_single_image(model, image_path, output_dir):
    """测试单张图片"""
    print(f"\n📷 测试图片: {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        print("❌ 无法读取图片")
        return

    h, w = image.shape[:2]
    print(f"   原图尺寸: {w}x{h}")

    # 畸变矫正
    proc_img = rectify_image(image, RTG_CODE, CAMERA_ID)
    ph, pw = proc_img.shape[:2]
    print(f"   处理后尺寸: {pw}x{ph}")

    # 推理
    result, inference_time = infer_on_image_array(model, proc_img)

    num_boxes = get_num_boxes(result)
    num_masks = get_num_masks(result)

    print(f"   检测框: {num_boxes}")
    print(f"   分割掩码: {num_masks}")
    print(f"   推理时间: {inference_time:.1f}ms")
    print_unique_classes_if_needed(result)

    if num_boxes > 0:
        print(f"\n   检测对象详情:")
        for i in range(num_boxes):
            box = result.boxes[i]
            cls_id = int(box.cls[0]) if hasattr(box, "cls") and box.cls is not None else -1
            conf = float(box.conf[0]) if hasattr(box, "conf") and box.conf is not None else 0.0
            class_name = get_safe_class_name(model, cls_id)
            print(f"     对象{i + 1}: {class_name} ({conf:.2%})")

    # 保存结果
    vis = safe_plot_result(result, model)
    info_lines = [
        f"RTG: {RTG_CODE} | CameraID: {CAMERA_ID}",
        f"Rectify: {ENABLE_RECTIFY}",
        f"Boxes: {num_boxes} | Masks: {num_masks} | Time: {inference_time:.1f}ms"
    ]
    vis = annotate_frame_info(vis, info_lines)

    output_path = Path(output_dir) / f"{Path(image_path).stem}_result.jpg"
    cv2.imwrite(str(output_path), vis)
    print(f"\n   ✅ 保存到: {output_path}")

    return result


def test_batch_images(model, image_dir, output_dir):
    """批量测试图片"""
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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
    print(f"   RTG_CODE: {RTG_CODE}")
    print(f"   CAMERA_ID: {CAMERA_ID}")
    print(f"   ENABLE_RECTIFY: {ENABLE_RECTIFY}")
    print("=" * 70)

    total_time = 0.0
    total_boxes = 0
    total_masks = 0
    detection_details = {}

    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] {image_path.name}")

        image = cv2.imread(str(image_path))
        if image is None:
            print("  ❌ 图片读取失败，跳过")
            continue

        proc_img = rectify_image(image, RTG_CODE, CAMERA_ID)
        result, inference_time = infer_on_image_array(model, proc_img)

        num_boxes = get_num_boxes(result)
        num_masks = get_num_masks(result)

        print(f"  检测框: {num_boxes} 个, 掩码: {num_masks} 个, 耗时: {inference_time:.1f}ms")
        print_unique_classes_if_needed(result)

        if num_boxes > 0:
            for j in range(num_boxes):
                box = result.boxes[j]
                cls_id = int(box.cls[0]) if hasattr(box, "cls") and box.cls is not None else -1
                class_name = get_safe_class_name(model, cls_id)
                detection_details[class_name] = detection_details.get(class_name, 0) + 1

        vis = safe_plot_result(result, model)
        info_lines = [
            f"RTG: {RTG_CODE} | CameraID: {CAMERA_ID}",
            f"Rectify: {ENABLE_RECTIFY}",
            f"Boxes: {num_boxes} | Masks: {num_masks} | Time: {inference_time:.1f}ms"
        ]
        vis = annotate_frame_info(vis, info_lines)

        output_path = output_dir / f"{image_path.stem}_result.jpg"
        cv2.imwrite(str(output_path), vis)

        total_time += inference_time
        total_boxes += num_boxes
        total_masks += num_masks

    print("\n" + "=" * 70)
    print("📊 批量测试汇总")
    print("=" * 70)
    print(f"总图片数: {len(image_files)}")
    print(f"总检测框数: {total_boxes}")
    print(f"总掩码数: {total_masks}")
    print(f"平均检测框数: {total_boxes / len(image_files):.1f} 个/图")
    print(f"平均掩码数: {total_masks / len(image_files):.1f} 个/图")
    print(f"总耗时: {total_time:.1f}ms")
    print(f"平均耗时: {total_time / len(image_files):.1f}ms/图")
    if total_time > 0:
        print(f"处理速度: {1000 / (total_time / len(image_files)):.1f} FPS")
    else:
        print("处理速度: 0 FPS")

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
    print(f"   RTG_CODE: {RTG_CODE}")
    print(f"   CAMERA_ID: {CAMERA_ID}")
    print(f"   ENABLE_RECTIFY: {ENABLE_RECTIFY}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("❌ 无法打开视频")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"   原始分辨率: {width}x{height}")
    print(f"   帧率: {fps:.2f} FPS")
    print(f"   总帧数: {total_frames}")
    print("=" * 70)

    output_path = output_dir / f"{video_path.stem}_result.mp4"
    writer = None

    frame_count = 0
    total_time = 0.0
    total_boxes = 0
    total_masks = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            proc_frame = rectify_image(frame, RTG_CODE, CAMERA_ID)

            result, inference_time = infer_on_image_array(model, proc_frame)
            num_boxes = get_num_boxes(result)
            num_masks = get_num_masks(result)

            vis_frame = safe_plot_result(result, model)
            safe_time = max(inference_time, 1e-6)

            info_lines = [
                f"Frame: {frame_count}",
                f"RTG: {RTG_CODE} | CameraID: {CAMERA_ID} | Rectify: {ENABLE_RECTIFY}",
                f"Boxes: {num_boxes} | Masks: {num_masks} | Time: {inference_time:.1f}ms | FPS: {1000 / safe_time:.1f}"
            ]
            vis_frame = annotate_frame_info(vis_frame, info_lines)

            if writer is None:
                out_h, out_w = vis_frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))

            writer.write(vis_frame)

            if SHOW_VIDEO:
                cv2.imshow('YOLO11 Segmentation + Rectify', vis_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⚠️ 用户中断")
                    break

            total_time += inference_time
            total_boxes += num_boxes
            total_masks += num_masks
            frame_count += 1

            if frame_count % 50 == 0:
                progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0.0
                avg_fps = 1000 / (total_time / frame_count) if total_time > 0 else 0.0
                print(f"  进度: {frame_count}/{total_frames} ({progress:.1f}%) | 平均FPS: {avg_fps:.1f}")

    except KeyboardInterrupt:
        print("\n⚠️ 用户中断")

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if SHOW_VIDEO:
            cv2.destroyAllWindows()

    print("\n" + "=" * 70)
    print("📊 视频测试汇总")
    print("=" * 70)
    print(f"处理帧数: {frame_count}")
    print(f"总检测框数: {total_boxes}")
    print(f"总掩码数: {total_masks}")
    print(f"平均检测框数: {total_boxes / frame_count:.1f} 个/帧" if frame_count > 0 else "平均检测框数: 0")
    print(f"平均掩码数: {total_masks / frame_count:.1f} 个/帧" if frame_count > 0 else "平均掩码数: 0")
    print(f"总耗时: {total_time:.1f}ms")
    print(f"平均耗时: {total_time / frame_count:.1f}ms/帧" if frame_count > 0 else "平均耗时: 0")
    print(f"处理速度: {1000 / (total_time / frame_count):.1f} FPS" if frame_count > 0 and total_time > 0 else "处理速度: 0")
    print(f"结果保存到: {output_path}")
    print("=" * 70)


def main():
    """主函数"""
    print("=" * 70)
    print("🚀 YOLO11 分割模型测试（含 C22/C23 畸变矫正）")
    print("=" * 70)
    print(f"模型权重: {WEIGHTS_PATH}")
    print(f"测试模式: {TEST_MODE}")
    print(f"输入源: {SOURCE_PATH}")
    print(f"置信度阈值: {CONF_THRESHOLD}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"RTG_CODE: {RTG_CODE}")
    print(f"CAMERA_ID: {CAMERA_ID}")
    print(f"ENABLE_RECTIFY: {ENABLE_RECTIFY}")
    print("=" * 70)

    if not Path(WEIGHTS_PATH).exists():
        print(f"\n❌ 模型权重不存在: {WEIGHTS_PATH}")
        print("请检查路径是否正确！")
        return

    if not Path(SOURCE_PATH).exists():
        print(f"\n❌ 输入源不存在: {SOURCE_PATH}")
        print("请检查路径是否正确！")
        return

    try:
        _ = get_camera_params(RTG_CODE, CAMERA_ID)
    except Exception as e:
        print(f"\n❌ 相机参数配置错误: {e}")
        return

    print("\n📦 加载模型...")
    try:
        # 关键修复：强制指定为 segment，避免 ONNX 被误判为 detect
        model = YOLO(WEIGHTS_PATH, task='segment')
        model.task = 'segment'
        print("✅ 模型加载成功")
        print(f"   类别: {model.names}")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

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