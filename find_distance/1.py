# -*- coding: utf-8 -*-
import cv2
from pathlib import Path

# =========================
# 输入图片文件夹
# =========================
INPUT_DIR = Path(r"D:\zhenjue_pro\find_distance\photo")

# 输出图片文件夹
OUTPUT_DIR = Path(r"D:\zhenjue_pro\find_distance")

# 支持的图片格式
IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

img_paths = [p for p in INPUT_DIR.iterdir() if p.suffix.lower() in IMG_EXTS]

print(f"共找到图片数量: {len(img_paths)}")

for img_path in img_paths:
    img = cv2.imread(str(img_path))

    if img is None:
        print(f"读取失败: {img_path}")
        continue

    # 旋转 180 度
    rotated = cv2.rotate(img, cv2.ROTATE_180)

    save_path = OUTPUT_DIR / img_path.name
    cv2.imwrite(str(save_path), rotated)

print("全部处理完成！")
print(f"保存路径: {OUTPUT_DIR}")