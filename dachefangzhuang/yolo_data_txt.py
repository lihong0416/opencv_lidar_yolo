#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import random
import shutil
from pathlib import Path
from collections import defaultdict

# =========================
# 1. 这里改成你自己的路径
# =========================
ROOT_DIR = r"D:\zhenjue\20260421_dachefangzhuang_seg\20260421_dachefangzhuang_seg\images"# 里面有 C18 和 C19
OUTPUT_DIR = r"D:\zhenjue\20260421_dachefangzhuang_seg\20260421_dachefangzhuang_seg\txt"        # 输出目录

# =========================
# 2. 划分比例
# =========================
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
RANDOM_SEED = 42

# =========================
# 3. 类别映射（按你的实际类别改）
# =========================
CLASS_MAP = {
    "truck": 0,
    "van": 1,
}

# 支持的图片后缀
IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def clamp(v, low=0.0, high=1.0):
    return max(low, min(high, v))


def find_image_for_json(json_path: Path):
    """
    优先找与 json 同名的图片
    """
    stem = json_path.stem
    parent = json_path.parent

    for ext in IMG_EXTS:
        img_path = parent / f"{stem}{ext}"
        if img_path.exists():
            return img_path

    # 如果 json 里面有 imagePath，也尝试读取
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        image_path_in_json = data.get("imagePath", "")
        if image_path_in_json:
            img_path = parent / Path(image_path_in_json).name
            if img_path.exists():
                return img_path
    except Exception:
        pass

    return None


def rectangle_to_polygon(points):
    """
    Labelme rectangle 两点 -> 四点 polygon
    """
    if len(points) != 2:
        return None
    (x1, y1), (x2, y2) = points
    xmin, xmax = min(x1, x2), max(x1, x2)
    ymin, ymax = min(y1, y2), max(y1, y2)
    return [
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
    ]


def convert_json_to_yolo_seg(json_path: Path, txt_path: Path):
    """
    Labelme JSON -> YOLO segmentation TXT
    支持 polygon / rectangle
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    img_w = data.get("imageWidth", None)
    img_h = data.get("imageHeight", None)
    shapes = data.get("shapes", [])

    if not img_w or not img_h:
        raise ValueError(f"json缺少 imageWidth/imageHeight: {json_path}")

    yolo_lines = []
    skipped = []

    for shape in shapes:
        label = shape.get("label", "")
        shape_type = shape.get("shape_type", "polygon")
        points = shape.get("points", [])

        if label not in CLASS_MAP:
            skipped.append(f"{label}（未在CLASS_MAP中定义，跳过）")
            continue

        if shape_type == "polygon":
            poly_points = points
        elif shape_type == "rectangle":
            poly_points = rectangle_to_polygon(points)
            if poly_points is None:
                skipped.append(f"{label}（rectangle点数异常，跳过）")
                continue
        else:
            skipped.append(f"{label}（{shape_type}，跳过）")
            continue

        if not poly_points or len(poly_points) < 3:
            skipped.append(f"{label}（点数不足3个，跳过）")
            continue

        class_id = CLASS_MAP[label]
        normalized = []

        for x, y in poly_points:
            nx = clamp(float(x) / float(img_w))
            ny = clamp(float(y) / float(img_h))
            normalized.extend([f"{nx:.6f}", f"{ny:.6f}"])

        line = f"{class_id} " + " ".join(normalized)
        yolo_lines.append(line)

    ensure_dir(txt_path.parent)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))

    return len(yolo_lines), skipped


def collect_samples(root_dir: Path):
    """
    递归收集所有 json，并寻找对应图片
    返回:
        samples = [
            {
                "camera": "C18",
                "json": Path(...),
                "image": Path(...),
                "rel_stem": "C18__xxx"
            },
            ...
        ]
    """
    samples = []
    missing_images = []

    json_files = list(root_dir.rglob("*.json"))
    json_files = [p for p in json_files if p.is_file()]

    for json_path in json_files:
        image_path = find_image_for_json(json_path)
        if image_path is None:
            missing_images.append(str(json_path))
            continue

        # 找相机文件夹名（例如 C18 / C19）
        camera = None
        for part in json_path.parts:
            if part.upper().startswith("C") and part[1:].isdigit():
                camera = part.upper()
                break
        if camera is None:
            camera = json_path.parent.name

        # 用相对路径生成唯一名字，避免重名
        rel_path = json_path.relative_to(root_dir)
        rel_stem = str(rel_path.with_suffix("")).replace("\\", "__").replace("/", "__")

        samples.append({
            "camera": camera,
            "json": json_path,
            "image": image_path,
            "rel_stem": rel_stem
        })

    return samples, missing_images


def split_list(items, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-8

    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    train_items = items[:n_train]
    val_items = items[n_train:n_train + n_val]
    test_items = items[n_train + n_val:]

    return train_items, val_items, test_items


def split_samples(samples):
    """
    按相机分组后分别划分，保证 C18/C19 都能进入 train/val/test
    """
    grouped = defaultdict(list)
    for s in samples:
        grouped[s["camera"]].append(s)

    train_set, val_set, test_set = [], [], []

    random.seed(RANDOM_SEED)

    for camera, items in grouped.items():
        random.shuffle(items)
        tr, va, te = split_list(items, TRAIN_RATIO, VAL_RATIO, TEST_RATIO)
        train_set.extend(tr)
        val_set.extend(va)
        test_set.extend(te)

    random.shuffle(train_set)
    random.shuffle(val_set)
    random.shuffle(test_set)

    return train_set, val_set, test_set


def copy_and_convert(samples, split_name, output_dir: Path):
    """
    复制图片 + 生成txt
    """
    img_out_dir = output_dir / "images" / split_name
    lbl_out_dir = output_dir / "labels" / split_name
    ensure_dir(img_out_dir)
    ensure_dir(lbl_out_dir)

    total_objs = 0
    total_files = 0
    total_skipped = []

    for sample in samples:
        src_img = sample["image"]
        src_json = sample["json"]
        rel_stem = sample["rel_stem"]

        dst_img = img_out_dir / f"{rel_stem}{src_img.suffix.lower()}"
        dst_txt = lbl_out_dir / f"{rel_stem}.txt"

        shutil.copy2(src_img, dst_img)
        n_obj, skipped = convert_json_to_yolo_seg(src_json, dst_txt)

        total_objs += n_obj
        total_files += 1
        if skipped:
            total_skipped.extend([f"{src_json.name}: {x}" for x in skipped])

    return total_files, total_objs, total_skipped


def write_yaml(output_dir: Path):
    names = [None] * len(CLASS_MAP)
    for k, v in CLASS_MAP.items():
        names[v] = k

    yaml_text = f"""path: {output_dir.as_posix()}
train: images/train
val: images/val
test: images/test

names:
"""
    for i, name in enumerate(names):
        yaml_text += f"  {i}: {name}\n"

    yaml_path = output_dir / "config.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)


def main():
    root_dir = Path(ROOT_DIR)
    output_dir = Path(OUTPUT_DIR)

    if not root_dir.exists():
        raise FileNotFoundError(f"ROOT_DIR 不存在: {root_dir}")

    ensure_dir(output_dir)

    print(f"开始扫描目录: {root_dir}")
    samples, missing_images = collect_samples(root_dir)

    print(f"找到可用样本数: {len(samples)}")
    print(f"缺少对应图片的json数: {len(missing_images)}")

    if len(samples) == 0:
        print("没有找到可用样本，程序结束。")
        return

    train_set, val_set, test_set = split_samples(samples)

    print("\n划分结果：")
    print(f"train: {len(train_set)}")
    print(f"val  : {len(val_set)}")
    print(f"test : {len(test_set)}")

    tr_files, tr_objs, tr_skipped = copy_and_convert(train_set, "train", output_dir)
    va_files, va_objs, va_skipped = copy_and_convert(val_set, "val", output_dir)
    te_files, te_objs, te_skipped = copy_and_convert(test_set, "test", output_dir)

    write_yaml(output_dir)

    print("\n===== 转换完成 =====")
    print(f"train: 文件 {tr_files}，目标 {tr_objs}")
    print(f"val  : 文件 {va_files}，目标 {va_objs}")
    print(f"test : 文件 {te_files}，目标 {te_objs}")
    print(f"总目标数: {tr_objs + va_objs + te_objs}")

    total_skipped = tr_skipped + va_skipped + te_skipped
    if total_skipped:
        print(f"\n跳过的标注共 {len(total_skipped)} 条，前20条如下：")
        for s in total_skipped[:20]:
            print(" -", s)

    if missing_images:
        print(f"\n缺少图片的json共 {len(missing_images)} 个，前20个如下：")
        for s in missing_images[:20]:
            print(" -", s)

    print(f"\n输出目录: {output_dir}")
    print("目录结构示例：")
    print(output_dir / "images" / "train")
    print(output_dir / "images" / "val")
    print(output_dir / "images" / "test")
    print(output_dir / "labels" / "train")
    print(output_dir / "labels" / "val")
    print(output_dir / "labels" / "test")
    print(output_dir / "config.yaml")


if __name__ == "__main__":
    main()