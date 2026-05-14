import cv2
import torch
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO


# "image" / "video" / "dir"
RUN_MODE = "video"

# 模型路径
WEIGHTS = r"D:\zhenjue_pro\dachefangzhuang\model\best_0507.pt"

# 输入路径
IMAGE_SOURCE = r"D:\zhenjue_pro\C20_000939_undistorted.jpg"
VIDEO_SOURCE = r"D:\zhenjue\output.mp4"
DIR_SOURCE   = r"D:\zhenjue\20260507\655\algl_gantry_collision_detect_package\zone2\32"

# 输出目录
SAVE_DIR = r"D:/zhenjue_pro/dachefangzhuang/output"
# 推理参数
IMGSZ = 640
CONF_THRES = 0.6
IOU_THRES = 0.50
DEVICE = "0" if torch.cuda.is_available() else "cpu"

# 显示
VIEW_IMG = False

# 只检测某些类别可写成 [0,1,2]，否则 None
CLASSES = None

# 线宽
LINE_THICKNESS = 3


# 2. 裁剪区域
# C18: 700, 0, 2410, 1440
#bucaijian :700, 0, 2560, 1440
# C19: 150, 0, 1900, 1440
#bucaijian:0, 0, 1900, 1440
# C20: 250, 0, 1950, 1440
#bucaijian:0, 0, 1950, 1440
# C21: 680, 0, 2320, 1440
#bucaijian:680, 0, 2560, 1440

CROP_X1 = 700
CROP_Y1 = 0
CROP_X2 = 2560
CROP_Y2 = 1440


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".mpeg", ".mpg", ".m4v"}


def get_source():
    if RUN_MODE == "image":
        return IMAGE_SOURCE
    elif RUN_MODE == "video":
        return VIDEO_SOURCE
    elif RUN_MODE == "dir":
        return DIR_SOURCE
    else:
        raise ValueError("RUN_MODE 只能是 image / video / dir")


def list_images(folder):
    folder = Path(folder)
    files = []
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            files.append(p)
    return sorted(files)


def crop_frame(img):
    """
    裁剪:
    x: 150~1900
    y: 0~1440
    """
    h, w = img.shape[:2]

    x1 = max(0, min(CROP_X1, w))
    y1 = max(0, min(CROP_Y1, h))
    x2 = max(0, min(CROP_X2, w))
    y2 = max(0, min(CROP_Y2, h))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"裁剪区域无效: ({x1}, {y1}) -> ({x2}, {y2}), 当前图像尺寸: {w}x{h}")

    return img[y1:y2, x1:x2]


def predict_and_plot(model, img):
    results = model.predict(
        source=img,
        imgsz=IMGSZ,
        conf=CONF_THRES,
        iou=IOU_THRES,
        device=DEVICE,
        classes=CLASSES,
        verbose=False
    )
    r = results[0]
    plotted = r.plot(line_width=LINE_THICKNESS)
    return plotted



# 4. 图片模式

def run_image(model, source, save_dir):
    img_path = Path(source)
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"图片读取失败: {img_path}")

    pbar = tqdm(total=1, desc="image", ncols=100)

    cropped = crop_frame(img)
    plotted = predict_and_plot(model, cropped)

    pbar.update(1)
    pbar.close()

    out_path = Path(save_dir) / img_path.name
    cv2.imwrite(str(out_path), plotted)

    if VIEW_IMG:
        cv2.imshow("result", plotted)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# 5. 文件夹模式

def run_dir(model, source, save_dir):
    image_files = list_images(source)
    if len(image_files) == 0:
        raise FileNotFoundError(f"目录下没有图片: {source}")

    pbar = tqdm(image_files, desc="dir", ncols=100)

    for img_path in pbar:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        cropped = crop_frame(img)
        plotted = predict_and_plot(model, cropped)

        out_path = Path(save_dir) / img_path.name
        cv2.imwrite(str(out_path), plotted)

        if VIEW_IMG:
            cv2.imshow("result", plotted)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    if VIEW_IMG:
        cv2.destroyAllWindows()


# 6. 视频模式（先裁剪，再检测）

def run_video(model, source, save_dir):
    video_path = Path(source)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"视频打开失败: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

    out_path = Path(save_dir) / f"{video_path.stem}_pred.mp4"

    writer = None
    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="video", ncols=100)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 先裁剪
        cropped = crop_frame(frame)

        # 再检测
        plotted = predict_and_plot(model, cropped)

        # 第一次拿到结果后，按裁剪后的尺寸初始化 writer
        if writer is None:
            out_h, out_w = plotted.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))

        writer.write(plotted)
        pbar.update(1)

        if VIEW_IMG:
            cv2.imshow("result", plotted)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    pbar.close()
    cap.release()

    if writer is not None:
        writer.release()

    if VIEW_IMG:
        cv2.destroyAllWindows()


# =========================
# 7. 主函数
# =========================

def main():
    source = get_source()

    if not Path(WEIGHTS).exists():
        raise FileNotFoundError(f"模型不存在: {WEIGHTS}")
    if not Path(source).exists():
        raise FileNotFoundError(f"输入路径不存在: {source}")

    save_dir = Path(SAVE_DIR) / RUN_MODE
    save_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(WEIGHTS)

    if RUN_MODE == "image":
        run_image(model, source, save_dir)
    elif RUN_MODE == "dir":
        run_dir(model, source, save_dir)
    elif RUN_MODE == "video":
        run_video(model, source, save_dir)

    print(f"\n结果已保存到: {save_dir}")


if __name__ == "__main__":
    main()