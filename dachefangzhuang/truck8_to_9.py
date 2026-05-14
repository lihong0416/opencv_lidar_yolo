# -*- coding: utf-8 -*-
from pathlib import Path
from tqdm import tqdm


# =========================
# 路径配置
# =========================
IMAGE_DIR = Path(r"D:\zhenjue\all_data_detect_0330V2_truck筛选\images\val")
LABEL_DIR = Path(r"D:\zhenjue\all_data_detect_0330V2_truck筛选\labels\val")

# True：只预览，不删除
# False：真正删除
DRY_RUN = False

# 支持的图片格式
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    print("=" * 80)
    print("同步 images/train 和 labels/train")
    print(f"图片目录: {IMAGE_DIR}")
    print(f"标签目录: {LABEL_DIR}")
    print(f"DRY_RUN = {DRY_RUN}")
    print("=" * 80)

    if not IMAGE_DIR.exists():
        print(f"图片目录不存在: {IMAGE_DIR}")
        return

    if not LABEL_DIR.exists():
        print(f"标签目录不存在: {LABEL_DIR}")
        return

    # 获取图片和标签
    image_files = []
    for p in IMAGE_DIR.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_SUFFIXES:
            image_files.append(p)

    label_files = sorted(LABEL_DIR.glob("*.txt"))

    # 文件名 stem 集合
    image_stems = {p.stem for p in image_files}
    label_stems = {p.stem for p in label_files}

    # 需要删除的图片：图片有，但 txt 没有
    delete_images = [p for p in image_files if p.stem not in label_stems]

    # 需要删除的 txt：txt 有，但图片没有
    delete_labels = [p for p in label_files if p.stem not in image_stems]

    # 保留数量
    keep_stems = image_stems & label_stems

    print("\n检查结果：")
    print(f"图片总数: {len(image_files)}")
    print(f"txt 标签总数: {len(label_files)}")
    print(f"同名匹配保留数量: {len(keep_stems)}")
    print(f"需要删除的孤立图片数量: {len(delete_images)}")
    print(f"需要删除的孤立 txt 数量: {len(delete_labels)}")

    # 保存预览清单
    preview_path = IMAGE_DIR.parent.parent / "sync_train_preview.txt"

    with open(preview_path, "w", encoding="utf-8") as f:
        f.write("需要删除的孤立图片：\n")
        for p in sorted(delete_images):
            f.write(str(p) + "\n")

        f.write("\n需要删除的孤立 txt：\n")
        for p in sorted(delete_labels):
            f.write(str(p) + "\n")

        f.write("\n保留的同名文件 stem：\n")
        for stem in sorted(keep_stems):
            f.write(stem + "\n")

    print(f"\n预览清单已保存到: {preview_path}")

    if DRY_RUN:
        print("\n当前 DRY_RUN=True，只预览，不会真正删除。")
        print("确认没问题后，把 DRY_RUN 改成 False 再运行。")
        return

    print("\n开始真正删除...")

    deleted_img_count = 0
    deleted_txt_count = 0

    for img_path in tqdm(delete_images, desc="删除孤立图片"):
        if img_path.exists():
            img_path.unlink()
            deleted_img_count += 1

    for txt_path in tqdm(delete_labels, desc="删除孤立 txt"):
        if txt_path.exists():
            txt_path.unlink()
            deleted_txt_count += 1

    print("\n删除完成")
    print(f"已删除孤立图片数量: {deleted_img_count}")
    print(f"已删除孤立 txt 数量: {deleted_txt_count}")


if __name__ == "__main__":
    main()