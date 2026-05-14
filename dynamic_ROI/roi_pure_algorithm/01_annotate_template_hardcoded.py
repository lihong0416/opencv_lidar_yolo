#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手工标定模板曲线 / 标定帧曲线
用法:
python 01_annotate_template.py \
    --image /path/to/frame.png \
    --out /path/to/template_C22.json \
    --camera C22 \
    --mode template \
    --n_ctrl 12

操作:
- 鼠标左键: 依次点击目标黄线上的点（按线的走向顺序点击）
- u: 撤销最后一个点
- c: 清空全部点
- s: 保存
- q / ESC: 退出
"""

import os
import json
import argparse
from typing import List, Tuple

import cv2
import numpy as np
from scipy.interpolate import splprep, splev

WINDOW_NAME = "annotate_curve"

# =========================
# 固定路径配置（按你的实际路径直接改这里）
# 不想再命令行传参时，直接修改下面这些绝对路径即可运行
# =========================
DEFAULT_IMAGE_PATH = r"D:\zhenjue_pro\dynamic_ROI\ROI\C23\frames\8.jpeg"
DEFAULT_OUT_JSON = r"D:\zhenjue_pro\dynamic_ROI\ROI\C23\test\C23_08.json"
DEFAULT_CAMERA = "C23"
DEFAULT_MODE = "sample"   # template 或 sample
DEFAULT_N_CTRL = 12
DEFAULT_CURVE_SAMPLES = 300

clicked_points: List[Tuple[int, int]] = []
base_image = None
preview_image = None


def fit_spline(points: np.ndarray, n_samples: int = 300, smooth: float = 0.0):
    if len(points) < 4:
        raise ValueError("至少需要4个点才能拟合样条曲线")
    x = points[:, 0]
    y = points[:, 1]
    d = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
    u = np.concatenate([[0], np.cumsum(d)])
    if u[-1] < 1e-6:
        raise ValueError("点过于接近，无法拟合")
    u = u / u[-1]
    tck, _ = splprep([x, y], u=u, s=smooth, k=min(3, len(points) - 1))
    uu = np.linspace(0, 1, n_samples)
    xs, ys = splev(uu, tck)
    return np.stack([xs, ys], axis=1), tck


def resample_polyline(points: np.ndarray, n_points: int):
    if len(points) < 2:
        raise ValueError("至少需要2个点才能重采样")
    seg = np.sqrt(np.sum(np.diff(points, axis=0) ** 2, axis=1))
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-6:
        return np.repeat(points[:1], n_points, axis=0)
    target = np.linspace(0, total, n_points)
    xs = np.interp(target, cum, points[:, 0])
    ys = np.interp(target, cum, points[:, 1])
    return np.stack([xs, ys], axis=1)


def draw_preview(img: np.ndarray, pts: List[Tuple[int, int]]):
    vis = img.copy()
    for i, p in enumerate(pts):
        cv2.circle(vis, p, 4, (0, 0, 255), -1)
        cv2.putText(vis, str(i + 1), (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if len(pts) >= 2:
        for i in range(len(pts) - 1):
            cv2.line(vis, pts[i], pts[i + 1], (255, 0, 0), 1)
    if len(pts) >= 4:
        try:
            dense, _ = fit_spline(np.array(pts, dtype=np.float32), n_samples=300, smooth=0.0)
            dense_i = dense.astype(np.int32)
            cv2.polylines(vis, [dense_i], False, (0, 255, 0), 2)
        except Exception:
            pass
    help_text = "L-click:add  u:undo  c:clear  s:save  q/ESC:quit"
    cv2.putText(vis, help_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return vis


def on_mouse(event, x, y, flags, param):
    global clicked_points, preview_image
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((int(x), int(y)))
        preview_image = draw_preview(base_image, clicked_points)


def main():
    global base_image, preview_image, clicked_points
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=DEFAULT_IMAGE_PATH, help="待标注图片路径")
    parser.add_argument("--out", default=DEFAULT_OUT_JSON, help="输出json路径")
    parser.add_argument("--camera", default=DEFAULT_CAMERA, help="相机名")
    parser.add_argument("--mode", choices=["template", "sample"], default=DEFAULT_MODE, help="template=模板帧, sample=标定样本帧")
    parser.add_argument("--n_ctrl", type=int, default=DEFAULT_N_CTRL, help="重采样后的控制点数量")
    parser.add_argument("--curve_samples", type=int, default=DEFAULT_CURVE_SAMPLES, help="保存的稠密曲线采样数")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    base_image = cv2.imread(args.image)
    if base_image is None:
        raise FileNotFoundError(f"无法读取图片: {args.image}")
    preview_image = draw_preview(base_image, clicked_points)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    while True:
        cv2.imshow(WINDOW_NAME, preview_image)
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord('q')):
            break
        elif key == ord('u'):
            if clicked_points:
                clicked_points.pop()
                preview_image = draw_preview(base_image, clicked_points)
        elif key == ord('c'):
            clicked_points = []
            preview_image = draw_preview(base_image, clicked_points)
        elif key == ord('s'):
            if len(clicked_points) < 4:
                print("至少点击4个点再保存")
                continue
            pts = np.array(clicked_points, dtype=np.float32)
            dense_curve, _ = fit_spline(pts, n_samples=args.curve_samples, smooth=0.0)
            ctrl_points = resample_polyline(dense_curve, args.n_ctrl)
            payload = {
                "camera": args.camera,
                "mode": args.mode,
                "image_path": os.path.abspath(args.image),
                "clicked_points": pts.tolist(),
                "control_points": ctrl_points.tolist(),
                "dense_curve": dense_curve.tolist(),
                "n_ctrl": int(args.n_ctrl),
                "curve_samples": int(args.curve_samples),
                "image_width": int(base_image.shape[1]),
                "image_height": int(base_image.shape[0]),
            }
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"已保存: {args.out}")
            # 额外保存可视化图
            vis = draw_preview(base_image, clicked_points)
            cv2.imwrite(os.path.splitext(args.out)[0] + "_vis.png", vis)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
