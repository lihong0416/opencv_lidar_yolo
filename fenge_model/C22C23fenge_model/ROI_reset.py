# -*- coding: utf-8 -*-
"""
先畸变矫正，再绘制 ROI 范围

"""

import json
import cv2
import numpy as np
from pathlib import Path


# =========================================================
# 1. 基本配置
# =========================================================
# 改成你的原图路径
IMAGE_PATH = r"D:\zhenjue_pro\fenge_model\C22C23fenge_model\655C22.jpg"

# JSON 保存目录
SAVE_DIR = r"D:\zhenjue_pro\find_distance\roi_json"

# 652 / 653 / 654 / 655
RTG_CODE = "655"

# 38 -> C22
# 39 -> C23
CAMERA_ID = 38

# 这个只是保存 JSON 时用，方便你后面放到 ROI_CONFIGS
SERVER_CODE = RTG_CODE
DEVICE_ID = CAMERA_ID


# =========================================================
# 2. 畸变矫正开关
# =========================================================
ENABLE_RECTIFY = True


# =========================================================
# 3. 矫正后是否继续裁剪
# =========================================================
# 注意：这里的裁剪是在“畸变矫正后的图”上裁剪，不是原图上裁剪
ENABLE_CROP_AFTER_RECTIFY = False

CROP_X1 = 0
CROP_Y1 = 0
CROP_X2 = 1900
CROP_Y2 = 1440


# =========================================================
# 4. 显示配置
# =========================================================
WINDOW_NAME = "Draw ROI After Rectify"

POINT_RADIUS = 5
LINE_THICKNESS = 2
FONT_SCALE = 0.7
FONT_THICKNESS = 2

# 如果图太大，打开这个开关，窗口会等比缩小显示
# 不影响最终保存的 ROI 坐标
LIMIT_TO_SCREEN = True
SCREEN_MAX_W = 1600
SCREEN_MAX_H = 900

PAD_COLOR = (0, 0, 0)


# =========================================================
# 5. 相机参数：来自 test_onnx_se.py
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
            "dist_coeffs": np.array([[
                -3.75064853e-01,
                1.58208971e-01,
                -3.67979631e-04,
                -4.06258302e-04,
                -3.56393210e-02
            ]], dtype=np.float32),
        },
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
            "dist_coeffs": np.array([[
                -3.75064853e-01,
                1.58208971e-01,
                -3.67979631e-04,
                -4.06258302e-04,
                -3.56393210e-02
            ]], dtype=np.float32),
        },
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
            "dist_coeffs": np.array([[
                -3.68561334e-01,
                1.49024853e-01,
                -2.91399535e-04,
                -2.05604660e-04,
                -3.21662318e-02
            ]], dtype=np.float32),
        },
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
            "dist_coeffs": np.array([[
                -3.75988509e-01,
                1.58865425e-01,
                -2.50223856e-04,
                5.66546514e-04,
                -3.64380771e-02
            ]], dtype=np.float32),
        },
    },
}


# =========================================================
# 6. 全局变量
# =========================================================
points_work = []          # 保存最终 ROI 点，坐标系是 work_img
base_img_work = None      # 畸变矫正后 + 可选裁剪后的图
process_info = {}

display_w = 0
display_h = 0
scale = 1.0
paste_x = 0
paste_y = 0


def get_camera_params(rtg_code, camera_id):
    if rtg_code not in CAMERA_PARAMS:
        raise ValueError(f"未知 RTG_CODE: {rtg_code}，请使用 652/653/654/655")

    if camera_id not in CAMERA_PARAMS[rtg_code]:
        raise ValueError(f"RTG {rtg_code} 下没有 CAMERA_ID={camera_id}，当前只支持 38(C22)、39(C23)")

    return CAMERA_PARAMS[rtg_code][camera_id]


def rectify_image(img, rtg_code, camera_id):
    """
    畸变矫正逻辑，和 test_onnx_se.py 保持一致：

    C22 / 38:
        getOptimalNewCameraMatrix + undistort + 固定裁剪 [335:1860, 200:3730]

    C23 / 39:
        直接 undistort
    """
    if not ENABLE_RECTIFY:
        info = {
            "enable_rectify": False,
            "camera_name": "none",
            "rectify_crop": None,
        }
        return img.copy(), info

    cam_info = get_camera_params(rtg_code, camera_id)
    cam_matrix = cam_info["matrix"]
    dist_coeffs = cam_info["dist_coeffs"]
    camera_name = cam_info["camera"]

    h, w = img.shape[:2]

    if camera_id == 38:
        new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
            cam_matrix,
            dist_coeffs,
            (w, h),
            alpha=1,
            centerPrincipalPoint=True
        )

        undistorted = cv2.undistort(
            img,
            cam_matrix,
            dist_coeffs,
            None,
            new_camera_matrix
        )

        # C22 固定裁剪，和 test_onnx_se.py 一致
        y1, y2 = 335, 1860
        x1, x2 = 200, 3730

        y1 = max(0, min(y1, undistorted.shape[0]))
        y2 = max(0, min(y2, undistorted.shape[0]))
        x1 = max(0, min(x1, undistorted.shape[1]))
        x2 = max(0, min(x2, undistorted.shape[1]))

        if x2 > x1 and y2 > y1:
            rectified = undistorted[y1:y2, x1:x2].copy()
            rectify_crop = {
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
            }
        else:
            rectified = undistorted.copy()
            rectify_crop = None

    elif camera_id == 39:
        rectified = cv2.undistort(img, cam_matrix, dist_coeffs)
        rectify_crop = None

    else:
        rectified = img.copy()
        rectify_crop = None

    info = {
        "enable_rectify": True,
        "camera_name": camera_name,
        "rectify_crop": rectify_crop,
    }

    return rectified, info


def crop_after_rectify(img):
    """
    对畸变矫正后的图继续裁剪。
    注意：这里的 CROP_X1 等坐标都是矫正后图像坐标，不是原图坐标。
    """
    if not ENABLE_CROP_AFTER_RECTIFY:
        h, w = img.shape[:2]
        return img.copy(), {
            "enable_crop_after_rectify": False,
            "crop_x1": 0,
            "crop_y1": 0,
            "crop_x2": w,
            "crop_y2": h,
        }

    h, w = img.shape[:2]

    x1 = max(0, min(CROP_X1, w))
    y1 = max(0, min(CROP_Y1, h))
    x2 = max(0, min(CROP_X2, w))
    y2 = max(0, min(CROP_Y2, h))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"裁剪区域无效: ({x1}, {y1}) -> ({x2}, {y2}), "
            f"当前矫正后图像尺寸: {w}x{h}"
        )

    return img[y1:y2, x1:x2].copy(), {
        "enable_crop_after_rectify": True,
        "crop_x1": int(x1),
        "crop_y1": int(y1),
        "crop_x2": int(x2),
        "crop_y2": int(y2),
    }


def prepare_display_layout():
    """
    根据 work_img 尺寸确定显示比例。
    只影响显示，不影响保存坐标。
    """
    global display_w, display_h, scale, paste_x, paste_y

    work_h, work_w = base_img_work.shape[:2]

    if LIMIT_TO_SCREEN:
        scale = min(
            SCREEN_MAX_W / float(work_w),
            SCREEN_MAX_H / float(work_h),
            1.0
        )
    else:
        scale = 1.0

    display_w = max(1, int(round(work_w * scale)))
    display_h = max(1, int(round(work_h * scale)))

    paste_x = 0
    paste_y = 0


def work_to_display_point(pt):
    x, y = pt
    dx = int(round(x * scale)) + paste_x
    dy = int(round(y * scale)) + paste_y
    return dx, dy


def display_to_work_point(x, y):
    work_h, work_w = base_img_work.shape[:2]

    local_x = x - paste_x
    local_y = y - paste_y

    wx = int(round(local_x / scale))
    wy = int(round(local_y / scale))

    wx = max(0, min(wx, work_w - 1))
    wy = max(0, min(wy, work_h - 1))

    return wx, wy


def build_display_canvas():
    canvas = base_img_work.copy()

    # 画点
    for i, (x, y) in enumerate(points_work):
        cv2.circle(canvas, (x, y), POINT_RADIUS, (0, 0, 255), -1)
        cv2.putText(
            canvas,
            str(i),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

    # 画线
    if len(points_work) >= 2:
        for i in range(len(points_work) - 1):
            cv2.line(canvas, points_work[i], points_work[i + 1], (0, 255, 0), LINE_THICKNESS)

    # 闭合 ROI
    if len(points_work) >= 3:
        cv2.line(canvas, points_work[-1], points_work[0], (0, 0, 255), LINE_THICKNESS)

    # 显示缩放
    if scale != 1.0:
        canvas_show = cv2.resize(
            canvas,
            (display_w, display_h),
            interpolation=cv2.INTER_LINEAR
        )
    else:
        canvas_show = canvas

    # 信息提示
    cv2.putText(
        canvas_show,
        "Left:add point | Right:undo | c:clear",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        FONT_SCALE,
        (0, 255, 0),
        FONT_THICKNESS,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas_show,
        "s/Enter/Space:save JSON | q/Esc:quit",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        FONT_SCALE,
        (0, 255, 0),
        FONT_THICKNESS,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas_show,
        f"RTG:{RTG_CODE} CameraID:{CAMERA_ID} Rectify:{ENABLE_RECTIFY} Points:{len(points_work)}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas_show,
        "Saved coords = rectified image coords after optional crop",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2,
        cv2.LINE_AA
    )

    return canvas_show


def redraw():
    canvas = build_display_canvas()
    cv2.imshow(WINDOW_NAME, canvas)


def mouse_callback(event, x, y, flags, param):
    global points_work

    if event == cv2.EVENT_LBUTTONDOWN:
        wx, wy = display_to_work_point(x, y)
        points_work.append((int(wx), int(wy)))
        redraw()

    elif event == cv2.EVENT_RBUTTONDOWN:
        if points_work:
            points_work.pop()
            redraw()


def save_json():
    if len(points_work) < 3:
        print("至少需要 3 个点才能保存 ROI。")
        return None

    save_dir = Path(SAVE_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)

    image_stem = Path(IMAGE_PATH).stem
    json_path = save_dir / f"{image_stem}_rectified_roi_for_configs.json"

    roi_points = [[int(x), int(y)] for x, y in points_work]

    data = {
        "server_code": SERVER_CODE,
        "device_id": DEVICE_ID,
        "rtg_code": RTG_CODE,
        "camera_id": CAMERA_ID,
        "image_path": IMAGE_PATH,

        "coordinate_system": "rectified_image_after_optional_crop",

        "enable_rectify": bool(ENABLE_RECTIFY),
        "rectify_info": process_info.get("rectify_info", {}),

        "enable_crop_after_rectify": bool(ENABLE_CROP_AFTER_RECTIFY),
        "crop_after_rectify_info": process_info.get("crop_after_rectify_info", {}),

        "original_image_size": process_info.get("original_image_size", {}),
        "rectified_image_size": process_info.get("rectified_image_size", {}),
        "work_image_size": {
            "width": int(base_img_work.shape[1]),
            "height": int(base_img_work.shape[0]),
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

    print("\n下面这组点就是 ROI_CONFIGS 用的点：")
    print(roi_points)

    print("\n可直接粘贴为：")
    print(f'"{SERVER_CODE}": {{')
    print(f"    {DEVICE_ID}: {roi_points}")
    print("}")

    print("\n注意：这组点是畸变矫正后坐标，不是原图坐标。")
    print("后续主程序必须先做同样的畸变矫正，再使用这组 ROI 点。")

    return json_path


def main():
    global base_img_work, process_info

    img_path = Path(IMAGE_PATH)
    if not img_path.exists():
        raise FileNotFoundError(f"图片不存在: {img_path}")

    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"图片读取失败: {img_path}")

    orig_h, orig_w = img.shape[:2]
    print("=" * 80)
    print("先畸变矫正，再绘制 ROI")
    print(f"原图路径: {img_path}")
    print(f"原图尺寸: {orig_w}x{orig_h}")
    print(f"RTG_CODE: {RTG_CODE}")
    print(f"CAMERA_ID: {CAMERA_ID}")
    print(f"ENABLE_RECTIFY: {ENABLE_RECTIFY}")
    print("=" * 80)

    # 1. 先畸变矫正
    rectified_img, rectify_info = rectify_image(img, RTG_CODE, CAMERA_ID)
    rect_h, rect_w = rectified_img.shape[:2]
    print(f"畸变矫正后尺寸: {rect_w}x{rect_h}")

    # 2. 再可选裁剪
    base_img_work, crop_info = crop_after_rectify(rectified_img)
    work_h, work_w = base_img_work.shape[:2]
    print(f"最终绘制 ROI 的图像尺寸: {work_w}x{work_h}")

    process_info = {
        "original_image_size": {
            "width": int(orig_w),
            "height": int(orig_h),
        },
        "rectified_image_size": {
            "width": int(rect_w),
            "height": int(rect_h),
        },
        "rectify_info": rectify_info,
        "crop_after_rectify_info": crop_info,
    }

    prepare_display_layout()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, display_w, display_h)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    redraw()

    while True:
        key = cv2.waitKey(20) & 0xFF

        if key == ord("c"):
            points_work.clear()
            redraw()

        elif key in [ord("s"), 13, 32]:
            if save_json() is not None:
                break

        elif key in [ord("q"), 27]:
            print("未保存，已退出。")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()