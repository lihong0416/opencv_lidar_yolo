# -*- coding: utf-8 -*-
import cv2
from pathlib import Path
import re


# =========================
# 配置路径
# =========================
IMAGE_DIR = Path(r"D:\zhenjue\a_youwenti")   # 图片文件夹
OUT_VIDEO = Path(r"D:\zhenjue\20260428fangzhuangUAT\img_video_0427\654\algl_gantry_collision_detect_package\zone2\32\output.mp4")  # 输出视频路径

FPS = 25  # 视频帧率

# 如果图片尺寸不一致：
# True  = 自动 resize 到第一张图的尺寸
# False = 遇到尺寸不一致的图片直接跳过
AUTO_RESIZE = True


def natural_sort_key(path: Path):
    """
    按自然顺序排序：
    例如 1.jpg, 2.jpg, 10.jpg，而不是 1.jpg, 10.jpg, 2.jpg
    """
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", path.name)
    ]


def images_to_video():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"图片文件夹不存在: {IMAGE_DIR}")

    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
        image_paths.extend(IMAGE_DIR.glob(ext))
        image_paths.extend(IMAGE_DIR.glob(ext.upper()))

    image_paths = sorted(image_paths, key=natural_sort_key)

    if len(image_paths) == 0:
        raise RuntimeError(f"没有找到图片: {IMAGE_DIR}")

    print(f"共找到图片数量: {len(image_paths)}")

    # 读取第一张图片，确定视频尺寸
    first_img = cv2.imread(str(image_paths[0]))
    if first_img is None:
        raise RuntimeError(f"第一张图片读取失败: {image_paths[0]}")

    height, width = first_img.shape[:2]
    print(f"视频尺寸: {width} x {height}")

    OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    # mp4 编码
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT_VIDEO), fourcc, FPS, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"视频写入器创建失败: {OUT_VIDEO}")

    valid_count = 0
    skip_count = 0

    for img_path in image_paths:
        img = cv2.imread(str(img_path))

        if img is None:
            print(f"[跳过] 图片读取失败: {img_path}")
            skip_count += 1
            continue

        h, w = img.shape[:2]

        if (w, h) != (width, height):
            if AUTO_RESIZE:
                img = cv2.resize(img, (width, height))
            else:
                print(f"[跳过] 尺寸不一致: {img_path}, 当前尺寸={w}x{h}")
                skip_count += 1
                continue

        writer.write(img)
        valid_count += 1

    writer.release()

    print("=" * 60)
    print(f"视频生成完成: {OUT_VIDEO}")
    print(f"写入帧数: {valid_count}")
    print(f"跳过图片: {skip_count}")
    print(f"FPS: {FPS}")
    print("=" * 60)


if __name__ == "__main__":
    images_to_video()