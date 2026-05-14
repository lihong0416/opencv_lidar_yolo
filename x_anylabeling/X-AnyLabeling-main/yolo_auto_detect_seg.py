# -*- coding: utf-8 -*-
"""
YOLO 目标检测模型 + SAM 自动生成 X-AnyLabeling JSON 标注文件

功能：
1. 不生成 YOLO txt
2. 直接生成 X-AnyLabeling 可读取的 .json
3. json 默认保存在图片同级目录
4. 打开 X-AnyLabeling 图片目录即可直接显示 polygon 标签
5. 支持 CPU/GPU 自动选择
6. 支持类别过滤
7. 支持 polygon 点数限制，避免标注点太多导致软件卡顿
"""

import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO, SAM


# =========================================================
# 1. 路径配置
# =========================================================

# 输入图片目录
IMAGE_DIR = Path(r"D:\zhenjue\20260508\人员检测_大车防撞_存图-0504_0505\655\gantry_collision\32")

# 你的 YOLO 目标检测模型
DET_MODEL = r"D:\zhenjue_pro\dachefangzhuang\model\best_0509_mubiaojianc.pt"

# SAM 模型
SAM_MODEL = r"D:\zhenjue_pro\x_anylabeling\X-AnyLabeling-main\sam3.pt"
# SAM_MODEL = "sam_b.pt"
# SAM_MODEL = "mobile_sam.pt"

# JSON 输出目录
OUT_JSON_DIR = IMAGE_DIR


# =========================================================
# 2. 推理参数
# =========================================================
DEVICE = "0"

# YOLO 检测置信度
# 自动标注建议不要太高，防止漏标
CONF = 0.5

# NMS 阈值
IOU = 0.45

# YOLO 输入尺寸
IMGSZ = 640

# 每张图最多检测多少个目标
MAX_DET = 200


# =========================================================
# 3. 类别配置
# =========================================================
# 这里必须和你的检测模型训练时 data.yaml 类别顺序一致

CLASS_NAMES = [
    "car",
    "container",
    "fence",
    "garbage",
    "ladder",
    "person",
    "rtg",
    "traffic_cones",
    "truck",
    "bigtruck",
]

# None 表示所有类别都生成 json
# 如果只想生成 person、rtg、truck，可以写 [5, 6, 8]
CLASSES = None
# CLASSES = [5, 6, 8]


# =========================================================
# 4. 类别重映射
# =========================================================
# 情况 A：json 里面仍然使用完整 10 类标签名，保持 None
CLASS_REMAP = None

# 情况 B：如果你只想生成 3 类：
# 0 person
# 1 rtg
# 2 truck
# 则这样设置：
# CLASSES = [5, 6, 8]
# CLASS_REMAP = {5: 0, 6: 1, 8: 2}
# CLASS_NAMES = ["person", "rtg", "truck"]


# =========================================================
# 5. polygon 点数控制
# =========================================================

# 每个目标最多保留多少个点
# 建议：
# 60  = 更快，边界更粗
# 100 = 推荐，速度和边界平衡
# 150 = 更细，但 X-AnyLabeling 可能稍卡
MAX_POLYGON_POINTS = 100

# 多边形简化强度
# 越大点越少，边界越粗
# 推荐 0.0015 ~ 0.003
POLYGON_EPSILON_RATIO = 0.002

# 面积太小的碎片直接丢掉
MIN_POLYGON_AREA = 20


# =========================================================
# 6. 其他配置
# =========================================================

# 没检测到目标的图片是否也生成空 json
CREATE_EMPTY_JSON = True

# 如果 json 已存在，是否覆盖
OVERWRITE_JSON = True

# X-AnyLabeling json 版本号
XANYLABELING_VERSION = "4.0.0-beta.2"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_device(device: str) -> str:
    """
    自动选择 device，避免 PyTorch 是 CPU 版时 device=0 报错。
    """
    if device != "auto":
        return device

    try:
        import torch

        if torch.cuda.is_available():
            print("检测到 CUDA，使用 GPU device=0")
            return "0"
        else:
            print("当前 PyTorch 未检测到 CUDA，自动使用 CPU")
            return "cpu"
    except Exception:
        print("torch 检测失败，自动使用 CPU")
        return "cpu"


def get_json_path_for_image(img_path: Path, image_dir: Path, out_json_dir: Path) -> Path:
    """
    获取图片对应的 json 保存路径。
    如果图片在子目录里，会保持同样的相对目录结构。
    """
    try:
        rel = img_path.relative_to(image_dir)
        return out_json_dir / rel.with_suffix(".json")
    except Exception:
        return out_json_dir / f"{img_path.stem}.json"


def get_image_path_in_json(img_path: Path, json_path: Path) -> str:
    """
    json 里面 imagePath 字段。
    如果 json 和图片在同一目录，写图片文件名最稳。
    """
    try:
        if img_path.parent.resolve() == json_path.parent.resolve():
            return img_path.name
    except Exception:
        pass

    return img_path.name


def class_id_to_label(cls_id: int):
    """
    类别 ID 转标签名，支持 CLASS_REMAP。
    """
    original_cls_id = cls_id

    if CLASS_REMAP is not None:
        if original_cls_id not in CLASS_REMAP:
            return None
        cls_id = CLASS_REMAP[original_cls_id]

    if cls_id < 0 or cls_id >= len(CLASS_NAMES):
        print(f"[警告] 类别 ID 越界：原始={original_cls_id}, 映射后={cls_id}")
        return None

    return CLASS_NAMES[cls_id]


def simplify_polygon_points(points, max_points=100, epsilon_ratio=0.002, min_area=20):
    """
    限制 polygon 点数。
    先用 cv2.approxPolyDP 简化边界；
    如果点数仍然过多，再均匀采样到 max_points。
    """
    if points is None or len(points) < 3:
        return []

    pts = np.asarray(points, dtype=np.float32)

    if pts.ndim != 2 or pts.shape[1] != 2:
        return []

    contour = pts.reshape(-1, 1, 2)

    # 面积太小的碎片不要
    area = abs(cv2.contourArea(contour))
    if area < min_area:
        return []

    perimeter = cv2.arcLength(contour, True)
    epsilon = max(1.0, epsilon_ratio * perimeter)

    best = contour

    for _ in range(20):
        approx = cv2.approxPolyDP(contour, epsilon, True)

        if len(approx) >= 3:
            best = approx

        if 3 <= len(approx) <= max_points:
            break

        epsilon *= 1.35

    simplified = best.reshape(-1, 2)

    # 如果还是太多点，均匀抽样
    if len(simplified) > max_points:
        idx = np.linspace(0, len(simplified) - 1, max_points, dtype=int)
        simplified = simplified[idx]

    if len(simplified) < 3:
        return []

    return [[float(x), float(y)] for x, y in simplified]


def segment_to_points(segment_xyn, img_w: int, img_h: int):
    """
    SAM 输出的 xyn 是归一化坐标。
    这里先转成像素坐标，再限制 polygon 点数。
    """
    points = []

    arr = np.asarray(segment_xyn, dtype=float)

    if arr.ndim != 2 or arr.shape[1] != 2:
        return points

    for x_norm, y_norm in arr:
        x_norm = max(0.0, min(1.0, float(x_norm)))
        y_norm = max(0.0, min(1.0, float(y_norm)))

        x = x_norm * img_w
        y = y_norm * img_h
        points.append([float(x), float(y)])

    points = simplify_polygon_points(
        points,
        max_points=MAX_POLYGON_POINTS,
        epsilon_ratio=POLYGON_EPSILON_RATIO,
        min_area=MIN_POLYGON_AREA,
    )

    return points


def make_empty_json(img_path: Path, image_dir: Path, out_json_dir: Path, img_w: int, img_h: int):
    """
    生成空 json，表示这张图没有目标。
    """
    json_path = get_json_path_for_image(img_path, image_dir, out_json_dir)

    if json_path.exists() and not OVERWRITE_JSON:
        return json_path

    json_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "version": XANYLABELING_VERSION,
        "flags": {},
        "shapes": [],
        "imagePath": get_image_path_in_json(img_path, json_path),
        "imageData": None,
        "imageHeight": int(img_h),
        "imageWidth": int(img_w),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return json_path


def save_xanylabeling_json(
    img_path: Path,
    image_dir: Path,
    out_json_dir: Path,
    shapes: list,
    img_w: int,
    img_h: int,
):
    """
    保存 X-AnyLabeling json。
    """
    json_path = get_json_path_for_image(img_path, image_dir, out_json_dir)

    if json_path.exists() and not OVERWRITE_JSON:
        return json_path

    json_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "version": XANYLABELING_VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": get_image_path_in_json(img_path, json_path),
        "imageData": None,
        "imageHeight": int(img_h),
        "imageWidth": int(img_w),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return json_path


def get_all_images(image_dir: Path):
    """
    获取图片列表。
    """
    images = [
        p for p in image_dir.rglob("*")
        if p.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(images)


def main():
    actual_device = resolve_device(DEVICE)

    print("=" * 80)
    print("YOLO 检测模型 + SAM 直接生成 X-AnyLabeling JSON")
    print("=" * 80)
    print(f"图片目录: {IMAGE_DIR}")
    print(f"检测模型: {DET_MODEL}")
    print(f"SAM 模型: {SAM_MODEL}")
    print(f"JSON 输出目录: {OUT_JSON_DIR}")
    print(f"DEVICE: {actual_device}")
    print(f"CONF: {CONF}")
    print(f"IOU: {IOU}")
    print(f"IMGSZ: {IMGSZ}")
    print(f"MAX_DET: {MAX_DET}")
    print(f"CLASSES: {CLASSES}")
    print(f"CLASS_REMAP: {CLASS_REMAP}")
    print(f"CLASS_NAMES: {CLASS_NAMES}")
    print(f"MAX_POLYGON_POINTS: {MAX_POLYGON_POINTS}")
    print(f"POLYGON_EPSILON_RATIO: {POLYGON_EPSILON_RATIO}")
    print(f"MIN_POLYGON_AREA: {MIN_POLYGON_AREA}")
    print("=" * 80)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"图片目录不存在: {IMAGE_DIR}")

    OUT_JSON_DIR.mkdir(parents=True, exist_ok=True)

    print("\n加载 YOLO 检测模型...")
    det_model = YOLO(str(DET_MODEL))

    print("加载 SAM 模型...")
    sam_model = SAM(str(SAM_MODEL))

    print("\n开始推理并生成 JSON...")

    det_results = det_model(
        source=str(IMAGE_DIR),
        stream=True,
        device=actual_device,
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
        max_det=MAX_DET,
        classes=CLASSES,
        verbose=False,
    )

    total_images = 0
    json_count = 0
    empty_json_count = 0
    total_shapes = 0
    failed_images = []

    for result in det_results:
        total_images += 1

        img_path = Path(result.path)
        orig_img = result.orig_img

        if orig_img is None:
            print(f"[跳过] 无法获取原图: {img_path}")
            failed_images.append(str(img_path))
            continue

        img_h, img_w = orig_img.shape[:2]
        shapes = []

        # 没有检测框
        if result.boxes is None or len(result.boxes) == 0:
            if CREATE_EMPTY_JSON:
                make_empty_json(img_path, IMAGE_DIR, OUT_JSON_DIR, img_w, img_h)
                json_count += 1
                empty_json_count += 1

            if total_images % 20 == 0:
                print(f"[{total_images}] 已处理，json={json_count}, shapes={total_shapes}")
            continue

        # YOLO 检测框
        boxes_xyxy = result.boxes.xyxy
        class_ids = result.boxes.cls.int().tolist()
        confs = result.boxes.conf.tolist() if result.boxes.conf is not None else [None] * len(class_ids)

        # 转成 numpy/list，避免 device tensor 问题
        try:
            boxes_for_sam = boxes_xyxy.detach().cpu().numpy()
        except Exception:
            boxes_for_sam = np.asarray(boxes_xyxy)

        # SAM 根据 YOLO 检测框生成 mask
        try:
            sam_results = sam_model(
                orig_img,
                bboxes=boxes_for_sam,
                verbose=False,
                save=False,
                device=actual_device,
            )
        except Exception as e:
            print(f"[失败] SAM 推理失败: {img_path}")
            print(f"原因: {e}")
            failed_images.append(str(img_path))

            if CREATE_EMPTY_JSON:
                make_empty_json(img_path, IMAGE_DIR, OUT_JSON_DIR, img_w, img_h)
                json_count += 1
                empty_json_count += 1
            continue

        if not sam_results or sam_results[0].masks is None:
            if CREATE_EMPTY_JSON:
                make_empty_json(img_path, IMAGE_DIR, OUT_JSON_DIR, img_w, img_h)
                json_count += 1
                empty_json_count += 1
            continue

        # SAM 输出 polygon
        segments = sam_results[0].masks.xyn

        for i, seg in enumerate(segments):
            if i >= len(class_ids):
                break

            if seg is None or len(seg) < 3:
                continue

            label = class_id_to_label(class_ids[i])
            if label is None:
                continue

            points = segment_to_points(seg, img_w, img_h)

            if len(points) < 3:
                continue

            score = None
            if i < len(confs) and confs[i] is not None:
                score = float(confs[i])

            shape = {
                "label": label,
                "score": score,
                "points": points,
                "group_id": None,
                "description": "",
                "difficult": False,
                "shape_type": "polygon",
                "flags": {},
                "attributes": {},
                "kie_linking": [],
            }

            shapes.append(shape)

        if shapes or CREATE_EMPTY_JSON:
            save_xanylabeling_json(
                img_path=img_path,
                image_dir=IMAGE_DIR,
                out_json_dir=OUT_JSON_DIR,
                shapes=shapes,
                img_w=img_w,
                img_h=img_h,
            )

            json_count += 1
            total_shapes += len(shapes)

            if len(shapes) == 0:
                empty_json_count += 1

        if total_images % 20 == 0:
            print(f"[{total_images}] 已处理，json={json_count}, shapes={total_shapes}")

    print("\n" + "=" * 80)
    print("处理完成")
    print("=" * 80)
    print(f"处理图片数: {total_images}")
    print(f"生成 json 数: {json_count}")
    print(f"空 json 数: {empty_json_count}")
    print(f"总 polygon 目标数: {total_shapes}")
    print(f"失败图片数: {len(failed_images)}")

    if failed_images:
        print("\n前 20 个失败图片：")
        for p in failed_images[:20]:
            print("  ", p)

    print("\n现在直接用 X-AnyLabeling 打开图片目录即可显示标签：")
    print(IMAGE_DIR)
    print("=" * 80)


if __name__ == "__main__":
    main()