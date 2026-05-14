# -*- coding: utf-8 -*-
import json
import cv2
from pathlib import Path

# =========================================================
# 1. 基本配置
# =========================================================
# 改成你的原图路径
IMAGE_PATH = r"D:\zhenjue_pro\find_distance\ceju\654_C19.jpg"

# JSON 保存目录
SAVE_DIR = r"D:\zhenjue_pro\find_distance\bucaijianroi_json"

# 仅用于保存时提示你对应哪一组
SERVER_CODE = "654"
# 29 -> C18, 30 -> C19, 31 -> C20, 32 -> C21
DEVICE_ID = 30

# =========================================================
# 2. 裁剪尺寸（必须和你主程序保持一致）
#    你后面自己改这里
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
CROP_X2 = 2100
CROP_Y2 = 1440

# =========================================================
# 3. 显示配置
# =========================================================
WINDOW_NAME = "Draw ROI (aligned with ROI_CONFIGS)"
POINT_RADIUS = 4
LINE_THICKNESS = 2
FONT_SCALE = 0.7
FONT_THICKNESS = 2

# True：窗口按原图尺寸打开，但不拉伸图像，空余区域补黑边
# False：窗口按裁剪后尺寸打开
DISPLAY_AS_ORIGINAL_SIZE = True

# 如果原图尺寸太大，屏幕放不下，可以打开这个限制
# 不影响最终保存的 roi_points（仍然是裁剪后坐标）
LIMIT_TO_SCREEN = False
SCREEN_MAX_W = 1600
SCREEN_MAX_H = 900

# 黑边颜色
PAD_COLOR = (0, 0, 0)

# =========================================================
# 全局变量
# =========================================================
points_crop = []          # 保存“裁剪后坐标”，直接对齐 ROI_CONFIGS
base_img_crop = None      # 裁剪后的原图
crop_info = {}

display_w = 0             # 实际显示画布宽
display_h = 0             # 实际显示画布高

paste_x = 0               # 裁剪图贴到显示画布中的左上角 x
paste_y = 0               # 裁剪图贴到显示画布中的左上角 y
scale = 1.0               # 裁剪图到显示画布中的缩放比例（统一等比）


def crop_frame(img):
    """
    与你主程序保持一致：返回裁剪后的图像
    """
    h, w = img.shape[:2]

    x1 = max(0, min(CROP_X1, w))
    y1 = max(0, min(CROP_Y1, h))
    x2 = max(0, min(CROP_X2, w))
    y2 = max(0, min(CROP_Y2, h))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"裁剪区域无效: ({x1}, {y1}) -> ({x2}, {y2}), 当前图像尺寸: {w}x{h}")

    return img[y1:y2, x1:x2].copy(), {
        "orig_w": w,
        "orig_h": h,
        "crop_x1": x1,
        "crop_y1": y1,
        "crop_x2": x2,
        "crop_y2": y2,
    }


def prepare_display_layout():
    """
    只决定显示方式，不改变保存坐标体系。
    最终保存的仍然是“裁剪后坐标”。

    正确做法：
    - 如果要求按原图尺寸显示，不是把裁剪图强行拉伸到原图尺寸
    - 而是在原图尺寸画布里按原比例贴入裁剪图，多余区域补黑边
    """
    global display_w, display_h, paste_x, paste_y, scale

    crop_h, crop_w = base_img_crop.shape[:2]
    orig_w = crop_info["orig_w"]
    orig_h = crop_info["orig_h"]

    if DISPLAY_AS_ORIGINAL_SIZE:
        target_w = orig_w
        target_h = orig_h
    else:
        target_w = crop_w
        target_h = crop_h

    # 若限制到屏幕内，则对整个“显示画布”做等比缩小
    if LIMIT_TO_SCREEN:
        canvas_ratio = min(SCREEN_MAX_W / float(target_w), SCREEN_MAX_H / float(target_h), 1.0)
        target_w = max(1, int(round(target_w * canvas_ratio)))
        target_h = max(1, int(round(target_h * canvas_ratio)))

    display_w = int(target_w)
    display_h = int(target_h)

    # 计算：裁剪图如何等比例贴入显示画布
    scale = min(display_w / float(crop_w), display_h / float(crop_h))
    render_w = max(1, int(round(crop_w * scale)))
    render_h = max(1, int(round(crop_h * scale)))

    paste_x = (display_w - render_w) // 2
    paste_y = (display_h - render_h) // 2


def crop_to_display_point(pt):
    """
    裁剪后坐标 -> 显示坐标
    """
    x, y = pt
    dx = int(round(x * scale)) + paste_x
    dy = int(round(y * scale)) + paste_y

    dx = max(0, min(dx, display_w - 1))
    dy = max(0, min(dy, display_h - 1))
    return dx, dy


def display_to_crop_point(x, y):
    """
    显示坐标 -> 裁剪后坐标
    保证保存出来的点仍然能直接替换 ROI_CONFIGS
    """
    crop_h, crop_w = base_img_crop.shape[:2]

    # 先去掉贴图偏移
    local_x = x - paste_x
    local_y = y - paste_y

    # 如果点在黑边区域，则钳制到图像边界
    render_w = int(round(crop_w * scale))
    render_h = int(round(crop_h * scale))

    local_x = max(0, min(local_x, render_w - 1))
    local_y = max(0, min(local_y, render_h - 1))

    cx = int(round(local_x / scale))
    cy = int(round(local_y / scale))

    cx = max(0, min(cx, crop_w - 1))
    cy = max(0, min(cy, crop_h - 1))
    return cx, cy


def build_display_canvas():
    """
    先在裁剪后图上画点和线，再按原比例贴到显示画布上
    不做拉伸
    """
    canvas_crop = base_img_crop.copy()

    for i, (x, y) in enumerate(points_crop):
        cv2.circle(canvas_crop, (x, y), POINT_RADIUS, (0, 0, 255), -1)
        cv2.putText(
            canvas_crop,
            str(i),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if len(points_crop) >= 2:
        for i in range(len(points_crop) - 1):
            cv2.line(canvas_crop, points_crop[i], points_crop[i + 1], (0, 255, 0), LINE_THICKNESS)

    if len(points_crop) >= 3:
        cv2.line(canvas_crop, points_crop[-1], points_crop[0], (0, 0, 255), LINE_THICKNESS)

    crop_h, crop_w = canvas_crop.shape[:2]
    render_w = max(1, int(round(crop_w * scale)))
    render_h = max(1, int(round(crop_h * scale)))

    # 等比缩放裁剪图
    if (render_w, render_h) != (crop_w, crop_h):
        crop_show = cv2.resize(canvas_crop, (render_w, render_h), interpolation=cv2.INTER_LINEAR)
    else:
        crop_show = canvas_crop

    # 原图尺寸（或限制后的尺寸）画布，四周补黑边
    canvas_show = np_full((display_h, display_w, 3), PAD_COLOR, dtype="uint8")
    canvas_show[paste_y:paste_y + render_h, paste_x:paste_x + render_w] = crop_show

    # 画一个贴图边框，方便你看清楚图像范围
    cv2.rectangle(
        canvas_show,
        (paste_x, paste_y),
        (paste_x + render_w - 1, paste_y + render_h - 1),
        (255, 255, 0),
        1
    )

    cv2.putText(canvas_show, "Left:add point | Right:undo | c:clear", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (0, 255, 0), FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(canvas_show, "s/Enter/Space:save JSON | q/Esc:quit", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (0, 255, 0), FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(canvas_show, f"Current points: {len(points_crop)}", (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (0, 255, 255), FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(canvas_show, f"Saved coords = cropped coords", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas_show, f"Canvas = {display_w}x{display_h} | Crop image shown with aspect ratio kept", (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)

    return canvas_show


def np_full(shape, color, dtype="uint8"):
    """
    生成纯色画布，避免额外依赖 numpy 导入名冲突
    """
    import numpy as np
    arr = np.zeros(shape, dtype=dtype)
    arr[:, :] = color
    return arr


def redraw():
    canvas = build_display_canvas()
    cv2.imshow(WINDOW_NAME, canvas)


def mouse_callback(event, x, y, flags, param):
    global points_crop

    if event == cv2.EVENT_LBUTTONDOWN:
        cx, cy = display_to_crop_point(x, y)
        points_crop.append((int(cx), int(cy)))
        redraw()

    elif event == cv2.EVENT_RBUTTONDOWN:
        if points_crop:
            points_crop.pop()
            redraw()


def save_json():
    if len(points_crop) < 3:
        print("至少需要 3 个点才能保存 ROI。")
        return None

    save_dir = Path(SAVE_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)

    image_stem = Path(IMAGE_PATH).stem
    json_path = save_dir / f"{image_stem}_roi_for_configs.json"

    roi_points = [[int(x), int(y)] for x, y in points_crop]

    data = {
        "server_code": SERVER_CODE,
        "device_id": DEVICE_ID,
        "image_path": IMAGE_PATH,
        "enable_crop": bool(ENABLE_CROP),
        "crop_rect": {
            "x1": int(crop_info["crop_x1"]),
            "y1": int(crop_info["crop_y1"]),
            "x2": int(crop_info["crop_x2"]),
            "y2": int(crop_info["crop_y2"]),
        },
        "original_image_size": {
            "width": int(crop_info["orig_w"]),
            "height": int(crop_info["orig_h"]),
        },
        "cropped_image_size": {
            "width": int(base_img_crop.shape[1]),
            "height": int(base_img_crop.shape[0]),
        },
        "display_canvas_size": {
            "width": int(display_w),
            "height": int(display_h),
        },
        "display_crop_paste_rect": {
            "x": int(paste_x),
            "y": int(paste_y),
            "width": int(round(base_img_crop.shape[1] * scale)),
            "height": int(round(base_img_crop.shape[0] * scale)),
        },
        "roi_points": roi_points,
        "roi_configs_format": {
            SERVER_CODE: {
                str(DEVICE_ID): roi_points
            }
        }
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("\nJSON 已保存：")
    print(json_path)
    print("\n下面这组点就是“裁剪后坐标”，可直接替换 ROI_CONFIGS：")
    print(roi_points)
    print("\n可直接粘贴为：")
    print(f'"{SERVER_CODE}": {{')
    print(f"    {DEVICE_ID}: {roi_points}")
    print("}")

    return json_path


def main():
    global base_img_crop, crop_info

    img_path = Path(IMAGE_PATH)
    if not img_path.exists():
        raise FileNotFoundError(f"图片不存在: {img_path}")

    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"图片读取失败: {img_path}")

    if ENABLE_CROP:
        base_img_crop, crop_info = crop_frame(img)
    else:
        base_img_crop = img.copy()
        h, w = img.shape[:2]
        crop_info = {
            "orig_w": w,
            "orig_h": h,
            "crop_x1": 0,
            "crop_y1": 0,
            "crop_x2": w,
            "crop_y2": h,
        }

    prepare_display_layout()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, display_w, display_h)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    redraw()

    while True:
        key = cv2.waitKey(20) & 0xFF

        if key == ord('c'):
            points_crop.clear()
            redraw()
        elif key in [ord('s'), 13, 32]:
            if save_json() is not None:
                break
        elif key in [ord('q'), 27]:
            print("未保存，已退出。")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()