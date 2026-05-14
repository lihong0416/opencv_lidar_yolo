# -*- coding: utf-8 -*-
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO


# =========================================================
# 1. 运行模式
# =========================================================
# "image" / "video" / "dir"
RUN_MODE = "video"

# 模型路径
WEIGHTS = r"D:\zhenjue_pro\dachefangzhuang\best_0416.pt"

# 输入路径
IMAGE_SOURCE = r"D:\zhenjue_pro\dachefangzhuang\img_v3_0210r_a4fe8cf4-9009-43f0-8e8d-44a7f675c10g.jpg"
VIDEO_SOURCE = r"D:\BaiduNetdiskDownload\20260417\655-Fzhuang\C20\C20_20260417_192300_20260417_202500_1.mp4"
DIR_SOURCE = r"/home/wxx/workspace/HIT/lh_test/lh_data/C18photo"

# 输出目录
SAVE_DIR = r"D:/zhenjue_pro/dachefangzhuang/output/"

# 推理参数
IMGSZ = 640
CONF_THRES = 0.55
IOU_THRES = 0.50
DEVICE = "0" if torch.cuda.is_available() else "cpu"

# 显示
VIEW_IMG = False

# 只检测某些类别可写成 [0,1,2]，否则 None
CLASSES = None

# 线宽
LINE_THICKNESS = 2


# =========================================================
# 2. 功能开关
# =========================================================
# True：计算并显示 bbox 与待测区域交集面积占 bbox 面积比例
# False：不计算比例、不显示比例
ENABLE_RATIO = True

# True：计算并显示距离
# False：不计算距离、不显示距离
ENABLE_DISTANCE = True

# True：显示测距参考点
# False：不显示测距参考点
SHOW_DISTANCE_POINT = True


# =========================================================
# 3. 当前设备配置
# =========================================================
# 652 / 653 / 654 / 655
SERVER_CODE = "655"

# 29 -> C18, 30 -> C19, 31 -> C20, 32 -> C21
DEVICE_ID = 31

# 如果你想手工覆盖 ROI，就打开这个开关
USE_CUSTOM_ROI = False

# 自定义 ROI
# 注意：这里的坐标类型由 ROI_COORD_MODE 决定
CUSTOM_ROI_POINTS = [
    # (x1, y1),
    # (x2, y2),
    # (x3, y3),
    # ...
]

# ROI_CONFIGS / CUSTOM_ROI_POINTS 的坐标模式：
# "original" : 原图坐标
# "cropped"  : 裁剪后坐标
ROI_COORD_MODE = "cropped"

# 这里只是留给你参考，不做任何打印、不做任何上报逻辑
RATIO_THRESHOLD = 0.10


# =========================================================
# 4. 裁剪区域
# =========================================================
# C18: 700, 0, 2410, 1440
#bucaijian :700, 0, 2560, 1440
# C19: 150, 0, 1900, 1440
#bucaijian:0, 0, 1900, 1440
# C20: 250, 0, 1950, 1440
#bucaijian:0, 0, 1950, 1440
# C21: 680, 0, 2320, 1440
#bucaijian:680, 0, 2560, 1440

ENABLE_CROP = True

CROP_X1 = 0
CROP_Y1 = 0
CROP_X2 = 1950
CROP_Y2 = 1440


# =========================================================
# 5. 测距配置
# =========================================================
# 这个开关只控制“参考点取左边界中点还是右边界中点”
# 但距离计算一律统一按“距原图左边的像素距离”来算
EDGE_POINT_MODE = "left"   # "left" / "right"


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".mpeg", ".mpg", ".m4v"}


# =========================================================
# 6. ROI 配置
# =========================================================
ROI_CONFIGS = {
    "652": {
        29: [(368, 0), (925, 0), (1342, 1439), (10, 1439)],
        30: [(803, 0), (1363, 0), (1677, 1439), (411, 1439)],
        31: [(790, 0), (1235, 0), (1448, 1439), (443, 1439)],
        32: [(488, 0), (909, 0), (1250, 1439), (250, 1439)],
    },

    "653": {
        29: [(85, 1439), (391, 0), (949, 0), (1319, 1439)],
        30: [(503, 1439), (860, 0), (1405, 0), (1709, 1439)],
        31: [(467, 1439), (814, 0), (1246, 0), (1454, 1439)],
        32: [(535, 0), (269, 1439), (1260, 1439), (960, 0)],
    },

    "654": {
        29: [(274, 0), (861, 0), (1223, 1439), (-53, 1439)],
        30: [(720, 0), (1280, 0), (1645, 1439), (380, 1439)],
        31: [(480, 612), (663, 0), (1082, 0), (1309, 1439), (313, 1439)],
        32: [(454, 0), (877, 0), (1060, 636), (1215, 1439), (228, 1439)],
    },

    # 你当前 655 这组是原图坐标
    "655": {
        29: [
            [1775, 185], [1393, 262], [1016, 356], [575, 488],
            [136, 635], [111, 918], [515, 1035], [1012, 1153], [1463, 1233], [1854, 1265]
        ],
        30: [
            [129, 128], [635, 221], [1051, 326], [1453, 451], [1726, 544], [1741, 838],
            [1531, 901], [1269, 973], [946, 1055], [584, 1138], [98, 1217], [14, 653], [58, 235]
        ],
        31: [
            [2, 267], [292, 286], [938, 387], [1265, 462], [1821, 594], [1821, 794],
            [1372, 873], [919, 943], [229, 1021], [172, 596], [5, 617]
        ],
        32: [
            [1877, 287], [1541, 311], [1071, 376], [513, 482], [113, 577],
            [110, 767], [460, 841], [790, 900], [1277, 974], [1665, 1025], [1729, 576], [1861, 566]
        ],
    },
}
'''
    "655": {
        29: [
            (1710, 240), (1209, 347), (869, 433), (606, 507), (178, 639),
            (178, 930), (624, 1049), (904, 1112), (1139, 1158),
            (1435, 1203), (1710, 1232)
        ],
        30: [
            (0, 207), (228, 241), (505, 294), (856, 374), (1318, 500),
            (1560, 576), (1560, 855), (1151, 982), (642, 1109),
            (312, 1177), (0, 1228)
        ],
        31: [
            (1, 116), (1551, 532), (1551, 807), (4, 1063)
        ],
        32: [
            (1638, 157), (149, 511), (128, 781), (1638, 1052)
        ],
    },
'''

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
    裁剪图像
    """
    h, w = img.shape[:2]

    x1 = max(0, min(CROP_X1, w))
    y1 = max(0, min(CROP_Y1, h))
    x2 = max(0, min(CROP_X2, w))
    y2 = max(0, min(CROP_Y2, h))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"裁剪区域无效: ({x1}, {y1}) -> ({x2}, {y2}), 当前图像尺寸: {w}x{h}")

    return img[y1:y2, x1:x2]


def get_crop_offsets():
    if ENABLE_CROP:
        return CROP_X1, CROP_Y1
    return 0, 0


def get_raw_roi_points():
    """
    先取出原始 ROI 点，不做坐标变换
    """
    if USE_CUSTOM_ROI:
        if len(CUSTOM_ROI_POINTS) < 3:
            raise ValueError("USE_CUSTOM_ROI=True 时，CUSTOM_ROI_POINTS 至少需要 3 个点")
        return np.array(CUSTOM_ROI_POINTS, dtype=np.float32).reshape(-1, 2)

    if SERVER_CODE not in ROI_CONFIGS:
        raise ValueError(f"SERVER_CODE={SERVER_CODE} 不存在，请检查 ROI_CONFIGS")

    if DEVICE_ID not in ROI_CONFIGS[SERVER_CODE]:
        raise ValueError(f"SERVER_CODE={SERVER_CODE} 下没有 DEVICE_ID={DEVICE_ID} 的 ROI")

    return np.array(ROI_CONFIGS[SERVER_CODE][DEVICE_ID], dtype=np.float32).reshape(-1, 2)


def convert_roi_to_work_coords(roi_points):
    """
    把 ROI 点转换到“当前 work_img 坐标系”

    规则：
    1) ENABLE_CROP = False:
       - 如果 ROI 是 original 坐标，直接用
       - 如果 ROI 是 cropped 坐标，加回裁剪偏移，映射到原图

    2) ENABLE_CROP = True:
       - 如果 ROI 是 original 坐标，减去裁剪偏移，映射到裁剪图
       - 如果 ROI 是 cropped 坐标，直接用
    """
    roi = np.array(roi_points, dtype=np.float32).reshape(-1, 2)

    if ROI_COORD_MODE not in ("original", "cropped"):
        raise ValueError("ROI_COORD_MODE 只能是 'original' 或 'cropped'")

    if ENABLE_CROP:
        if ROI_COORD_MODE == "original":
            roi[:, 0] -= CROP_X1
            roi[:, 1] -= CROP_Y1
    else:
        if ROI_COORD_MODE == "cropped":
            roi[:, 0] += CROP_X1
            roi[:, 1] += CROP_Y1

    return np.round(roi).astype(np.int32)


def get_active_roi_current():
    """
    返回当前 work_img 坐标系下的 ROI polygon
    """
    raw_roi = get_raw_roi_points()
    return convert_roi_to_work_coords(raw_roi)


def draw_roi(img, roi_points):
    if roi_points is None or len(roi_points) < 3:
        return
    cv2.polylines(img, [roi_points.reshape(-1, 1, 2)], isClosed=True, color=(0, 0, 255), thickness=2)


def compute_bbox_intersection_ratio(bbox, polygon_points):
    """
    计算：
        交集面积 / 目标框面积

    bbox: (x1, y1, x2, y2)
    polygon_points: Nx2
    """
    if polygon_points is None or len(polygon_points) < 3:
        return 0.0, 0, 0

    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0, 0

    poly = np.array(polygon_points, dtype=np.int32).reshape(-1, 2)

    min_x = int(min(x1, np.min(poly[:, 0])))
    min_y = int(min(y1, np.min(poly[:, 1])))
    max_x = int(max(x2, np.max(poly[:, 0])))
    max_y = int(max(y2, np.max(poly[:, 1])))

    w = max_x - min_x + 1
    h = max_y - min_y + 1

    if w <= 0 or h <= 0:
        return 0.0, 0, 0

    bbox_mask = np.zeros((h, w), dtype=np.uint8)
    poly_mask = np.zeros((h, w), dtype=np.uint8)

    bbox_pts = np.array([
        [x1 - min_x, y1 - min_y],
        [x2 - min_x, y1 - min_y],
        [x2 - min_x, y2 - min_y],
        [x1 - min_x, y2 - min_y],
    ], dtype=np.int32)

    poly_pts = poly.copy()
    poly_pts[:, 0] -= min_x
    poly_pts[:, 1] -= min_y

    cv2.fillPoly(bbox_mask, [bbox_pts], 1)
    cv2.fillPoly(poly_mask, [poly_pts], 1)

    bbox_area = int(np.count_nonzero(bbox_mask))

    if bbox_area <= 0:
        return 0.0, 0, 0

    intersection_mask = (bbox_mask > 0) & (poly_mask > 0)
    intersection_area = int(np.count_nonzero(intersection_mask))


    ratio = intersection_area / float(bbox_area)

    #print(intersection_area, float(bbox_area), ratio)
    #print(bbox,polygon_points)

    return ratio, intersection_area, bbox_area


def get_distance_ref_point(x1, y1, x2, y2):
    """
    测距参考点取法：
    - EDGE_POINT_MODE == "left"  : 取目标框左边界中点
    - EDGE_POINT_MODE == "right" : 取目标框右边界中点
    """
    cy = int(round((y1 + y2) / 2.0))

    if EDGE_POINT_MODE == "left":
        cx = int(round(x1))
    elif EDGE_POINT_MODE == "right":
        cx = int(round(x2))
    else:
        raise ValueError("EDGE_POINT_MODE 只能是 'left' 或 'right'")

    return cx, cy


def compute_distance(x, y, img_w, img_h):
    """
    统一测距公式：
    - x, y 是原图坐标系下的参考点
    - 不管参考点取左边界中点还是右边界中点，
      都统一按“距原图左边的像素距离”计算
    """
    px_from_left = x
    px = px_from_left

    a = 4.018893931220915e-12
    b = -8.956334785114993e-09
    c = 6.1797115330130245e-06
    d = 0.0033969622406395746
    e = 0.035576439952795504

    distance = a * px * px * px * px + b * px * px * px + c * px * px + d * px + e

    return distance, px_from_left


def draw_text_block(img, lines, x, y, color=(0, 255, 0), font_scale=0.55, thickness=2):
    """
    画多行文字背景块
    """
    if not lines:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    line_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    max_w = max(size[0] for size in line_sizes)
    line_h = max(size[1] for size in line_sizes)
    pad = 6
    gap = 6

    block_w = max_w + pad * 2
    block_h = len(lines) * line_h + (len(lines) - 1) * gap + pad * 2

    x = max(0, x)
    y = max(block_h + 2, y)

    pt1 = (x, y - block_h)
    pt2 = (x + block_w, y)

    cv2.rectangle(img, pt1, pt2, (0, 0, 0), -1)
    cv2.rectangle(img, pt1, pt2, color, 1)

    cur_y = y - block_h + pad + line_h
    for line in lines:
        cv2.putText(img, line, (x + pad, cur_y), font, font_scale, color, thickness, cv2.LINE_AA)
        cur_y += line_h + gap


def predict_and_annotate(model, img, roi_current):
    """
    输入原图，内部会先裁剪（如果开了），再检测，再画：
    - bbox
    - class/conf
    - ratio（可开关）
    - distance（可开关）

    注意：
    roi_current 必须已经是当前 work_img 坐标系
    """
    original_h, original_w = img.shape[:2]

    if ENABLE_CROP:
        work_img = crop_frame(img)
    else:
        work_img = img.copy()

    results = model.predict(
        source=work_img,
        imgsz=IMGSZ,
        conf=CONF_THRES,
        iou=IOU_THRES,
        device=DEVICE,
        classes=CLASSES,
        verbose=False
    )

    r = results[0]
    plotted = work_img.copy()

    if ENABLE_RATIO:
        draw_roi(plotted, roi_current)

    if r.boxes is None or len(r.boxes) == 0:
        return plotted

    boxes = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    clss = r.boxes.cls.cpu().numpy().astype(int)
    names = r.names

    crop_offset_x, crop_offset_y = get_crop_offsets()

    for box, conf, cls_id in zip(boxes, confs, clss):
        x1, y1, x2, y2 = box.tolist()
        x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))

        class_name = names.get(int(cls_id), str(cls_id))

        ratio = None
        if ENABLE_RATIO:
            ratio, intersection_area, bbox_area = compute_bbox_intersection_ratio(
                (x1, y1, x2, y2), roi_current
            )

        distance = None
        ref_x_cur, ref_y_cur = None, None

        if ENABLE_DISTANCE:
            # 1) 在当前 work_img 坐标系下，通过开关决定取左边界中点还是右边界中点
            ref_x_cur, ref_y_cur = get_distance_ref_point(x1, y1, x2, y2)

            # 2) 映射回原图坐标系
            ref_x_orig = ref_x_cur + crop_offset_x
            ref_y_orig = ref_y_cur + crop_offset_y

            # 3) 统一按“距原图左边的像素距离”计算
            distance, px_from_left = compute_distance(ref_x_orig, ref_y_orig, original_w, original_h)

        # 画框
        color = (0, 255, 0)
        cv2.rectangle(plotted, (x1, y1), (x2, y2), color, LINE_THICKNESS)

        # 画测距参考点
        if ENABLE_DISTANCE and SHOW_DISTANCE_POINT and ref_x_cur is not None and ref_y_cur is not None:
            cv2.circle(plotted, (ref_x_cur, ref_y_cur), 5, (0, 255, 255), -1)

        # 组织显示文字
        line1 = f"{class_name} {conf:.2f}"
        line2_parts = []

        if ENABLE_RATIO and ratio is not None:
            line2_parts.append(f"ratio:{ratio * 100:.2f}%")

        if ENABLE_DISTANCE and distance is not None:
            line2_parts.append(f"dist:{distance:.2f}m")

        lines = [line1]
        if line2_parts:
            lines.append(" | ".join(line2_parts))

        draw_text_block(plotted, lines, x1, max(30, y1 - 8), color=color, font_scale=0.55, thickness=2)

    return plotted


def run_image(model, source, save_dir, roi_current):
    img_path = Path(source)
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"图片读取失败: {img_path}")

    pbar = tqdm(total=1, desc="image", ncols=100)

    plotted = predict_and_annotate(model, img, roi_current)

    pbar.update(1)
    pbar.close()

    out_path = Path(save_dir) / img_path.name
    cv2.imwrite(str(out_path), plotted)

    if VIEW_IMG:
        cv2.imshow("result", plotted)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_dir(model, source, save_dir, roi_current):
    image_files = list_images(source)
    if len(image_files) == 0:
        raise FileNotFoundError(f"目录下没有图片: {source}")

    pbar = tqdm(image_files, desc="dir", ncols=100)

    for img_path in pbar:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        plotted = predict_and_annotate(model, img, roi_current)

        out_path = Path(save_dir) / img_path.name
        cv2.imwrite(str(out_path), plotted)

        if VIEW_IMG:
            cv2.imshow("result", plotted)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    if VIEW_IMG:
        cv2.destroyAllWindows()


def run_video(model, source, save_dir, roi_current):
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

        plotted = predict_and_annotate(model, frame, roi_current)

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


def main():
    source = get_source()

    if not Path(WEIGHTS).exists():
        raise FileNotFoundError(f"模型不存在: {WEIGHTS}")
    if not Path(source).exists():
        raise FileNotFoundError(f"输入路径不存在: {source}")

    roi_current = get_active_roi_current()

    save_dir = Path(SAVE_DIR) / RUN_MODE
    save_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(WEIGHTS)

    if RUN_MODE == "image":
        run_image(model, source, save_dir, roi_current)
    elif RUN_MODE == "dir":
        run_dir(model, source, save_dir, roi_current)
    elif RUN_MODE == "video":
        run_video(model, source, save_dir, roi_current)
    else:
        raise ValueError("RUN_MODE 只能是 image / video / dir")

    print(f"\n结果已保存到: {save_dir}")


if __name__ == "__main__":
    main()