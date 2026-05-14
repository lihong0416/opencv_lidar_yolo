r"""
纯算法实时曲线跟踪:
1) 传感器预测控制点
2) 沿预测曲线法线方向局部搜索黄色线
3) 残差平滑
4) 样条重拟合
5) 时序低通

支持三种输入:
- --video: 视频文件 + --log_csv: 每帧对应传感器数据
- --image_dir: 图片序列目录 + --log_csv
- --image: 单张图片 + --log_csv

日志CSV建议包含以下列:
frame_idx,offset_mm,angle_val,agss1,agss2
0,21,0.0002380952,876,880
1,40,0.0033333394,838,872
...

用法:
python 03_runtime_track_curve.py \
    --video /path/to/C22.mp4 \
    --log_csv /path/to/log_C22.csv \
    --template /path/to/template_C22.json \
    --mapping /path/to/mapping_C22.npz \
    --out /path/to/out_C22.mp4
"""

import os
import json
import glob
import argparse
from collections import deque

import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import splprep, splev

# 三选一：DEFAULT_VIDEO_PATH / DEFAULT_IMAGE_DIR / DEFAULT_IMAGE_PATH 至少填一个
# =========================
DEFAULT_VIDEO_PATH = r""     # 例如: D:\xxx\test.mp4
DEFAULT_IMAGE_DIR = r""      # 图片目录 D:\zhenjue_pro\dynamic_ROI\ROI\C22\test
DEFAULT_IMAGE_PATH = r"D:\zhenjue_pro\dynamic_ROI\ROI\C23\test\8.jpeg"    # 例如: D:\xxx\1.jpeg

DEFAULT_LOG_CSV = r"D:\zhenjue_pro\dynamic_ROI\ROI\C23\test\test_calib_C23.csv"   # 传感器数据
DEFAULT_TEMPLATE_JSON = r"D:\zhenjue_pro\dynamic_ROI\ROI\C23\template_C23_01.json"  # 基准模板
DEFAULT_MAPPING_NPZ = r"D:\zhenjue_pro\dynamic_ROI\ROI\C23\mapping_C23.npz"          # 映射文件

# 输出路径:
# 1) 写成 .mp4 / .avi / .mov / .mkv => 输出视频
# 2) 写成 .png / .jpg / .jpeg / .bmp =>
#    - 单张输入时输出单张图
#    - 多帧输入时自动保存到同名目录
# 3) 不写后缀，直接当目录保存图片序列
DEFAULT_OUT_VIDEO = r"D:\zhenjue_pro\dynamic_ROI\ROI\C23\output\validate_C23_08.png"

DEFAULT_SEARCH_HALF_WIDTH = 25
DEFAULT_CURVE_SAMPLES = 60
DEFAULT_TEMPORAL_ALPHA = 0.45
DEFAULT_SCORE_THRESH = 0.15
DEFAULT_SHOW = True


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_features(offset_mm, angle_val, agss1, agss2):
    da = agss2 - agss1
    ma = 0.5 * (agss1 + agss2)
    feat = np.array([
        1.0,
        offset_mm,
        angle_val,
        agss1,
        agss2,
        da,
        ma,
        offset_mm * angle_val,
        offset_mm * da,
        angle_val * da,
        offset_mm ** 2,
        angle_val ** 2,
        da ** 2,
    ], dtype=np.float64)
    return feat


def predict_ctrl(mapping_data, offset_mm, angle_val, agss1, agss2):
    feat = build_features(offset_mm, angle_val, agss1, agss2)
    mean = mapping_data["mean"]
    std = mapping_data["std"]
    x = (feat - mean) / std
    x[0] = 1.0
    delta = x @ mapping_data["W"]
    ctrl = mapping_data["template_ctrl"] + delta.reshape(-1, 2)
    return ctrl


def fit_spline_from_ctrl(ctrl_points: np.ndarray, n_samples: int = 200):
    x = ctrl_points[:, 0]
    y = ctrl_points[:, 1]
    d = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
    u = np.concatenate([[0], np.cumsum(d)])
    if u[-1] < 1e-6:
        return np.repeat(ctrl_points[:1], n_samples, axis=0)
    u = u / u[-1]
    k = min(3, len(ctrl_points) - 1)
    tck, _ = splprep([x, y], u=u, s=0.0, k=k)
    uu = np.linspace(0, 1, n_samples)
    xs, ys = splev(uu, tck)
    return np.stack([xs, ys], axis=1)


def compute_normals(curve: np.ndarray):
    prev = np.vstack([curve[0], curve[:-1]])
    nxt = np.vstack([curve[1:], curve[-1]])
    tangent = nxt - prev
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    norm[norm < 1e-6] = 1.0
    tangent = tangent / norm
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    return tangent, normal


def clip_points_to_image(pts: np.ndarray, w: int, h: int):
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    return pts


def sample_intensity(arr: np.ndarray, pts: np.ndarray):
    pts_i = np.rint(pts).astype(np.int32)
    h, w = arr.shape[:2]
    pts_i[:, 0] = np.clip(pts_i[:, 0], 0, w - 1)
    pts_i[:, 1] = np.clip(pts_i[:, 1], 0, h - 1)
    return arr[pts_i[:, 1], pts_i[:, 0]]


def preprocess_frame(frame_bgr: np.ndarray):
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gradx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gradx, grady)
    return lab, hsv, gray, grad


def yellow_score_along_normal(frame_bgr, lab, hsv, grad, center_pt, normal_vec, half_width=25, step=1.0):
    t_values = np.arange(-half_width, half_width + 1e-6, step, dtype=np.float32)
    cand = center_pt[None, :] + t_values[:, None] * normal_vec[None, :]
    h_img, w_img = frame_bgr.shape[:2]
    cand = clip_points_to_image(cand, w_img, h_img)

    lab_vals = sample_intensity(lab, cand)
    hsv_vals = sample_intensity(hsv, cand)
    grad_vals = sample_intensity(grad, cand).astype(np.float32)

    # OpenCV HSV: H in [0,179]
    H = hsv_vals[:, 0].astype(np.float32)
    S = hsv_vals[:, 1].astype(np.float32)
    V = hsv_vals[:, 2].astype(np.float32)

    L = lab_vals[:, 0].astype(np.float32)
    A = lab_vals[:, 1].astype(np.float32)
    B = lab_vals[:, 2].astype(np.float32)

    # 黄色得分（经验型，后续可按现场调）
    hue_score = np.exp(-((H - 25.0) ** 2) / (2 * 10.0 ** 2))
    sat_score = np.clip((S - 60.0) / 120.0, 0.0, 1.0)
    val_score = np.clip((V - 40.0) / 120.0, 0.0, 1.0)
    lab_yellow = np.clip((B - 135.0) / 60.0, 0.0, 1.0)
    lab_not_red = 1.0 - np.clip(np.abs(A - 128.0) / 35.0, 0.0, 1.0)
    grad_score = np.clip(grad_vals / 60.0, 0.0, 1.0)
    dist_penalty = 0.015 * np.abs(t_values)

    score = (
        0.30 * hue_score +
        0.15 * sat_score +
        0.10 * val_score +
        0.25 * lab_yellow +
        0.10 * lab_not_red +
        0.10 * grad_score -
        dist_penalty
    )

    best_idx = int(np.argmax(score))
    best_pt = cand[best_idx]
    best_t = float(t_values[best_idx])
    best_score = float(score[best_idx])
    return best_pt, best_t, best_score, cand, score


def robust_smooth_residuals(residuals: np.ndarray, max_jump: float = 8.0, win: int = 5):
    r = residuals.copy()
    for i in range(1, len(r)):
        if abs(r[i] - r[i - 1]) > max_jump:
            r[i] = r[i - 1]
    if win > 1:
        pad = win // 2
        rp = np.pad(r, (pad, pad), mode="edge")
        rr = np.zeros_like(r)
        for i in range(len(r)):
            rr[i] = np.median(rp[i:i + win])
        r = rr
    return r


def resample_polyline(points: np.ndarray, n_points: int):
    seg = np.sqrt(np.sum(np.diff(points, axis=0) ** 2, axis=1))
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-6:
        return np.repeat(points[:1], n_points, axis=0)
    target = np.linspace(0, total, n_points)
    xs = np.interp(target, cum, points[:, 0])
    ys = np.interp(target, cum, points[:, 1])
    return np.stack([xs, ys], axis=1)


def draw_curve(frame, curve, color=(0, 255, 0), thickness=2):
    if curve is None or len(curve) < 2:
        return frame
    pts = np.rint(curve).astype(np.int32)
    cv2.polylines(frame, [pts], False, color, thickness)
    return frame


def lowpass(curr: np.ndarray, prev: np.ndarray, alpha: float):
    if prev is None:
        return curr.copy()
    return alpha * curr + (1.0 - alpha) * prev


def load_frames_from_dir(image_dir: str):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp"]
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(image_dir, e)))
    files = sorted(files)
    return files


def get_sensor_row(df, frame_idx: int):
    row = df[df["frame_idx"] == frame_idx]
    if len(row) == 0:
        return None
    return row.iloc[0]


def is_video_output(path: str):
    ext = os.path.splitext(path)[1].lower()
    return ext in VIDEO_EXTS


def is_image_output(path: str):
    ext = os.path.splitext(path)[1].lower()
    return ext in IMAGE_EXTS


def make_output_writer(out_path: str, fps: float, w: int, h: int, total_frames: int):

    ext = os.path.splitext(out_path)[1].lower()

    if ext in VIDEO_EXTS:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        writer = cv2.VideoWriter(
            out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps if fps > 0 else 25.0,
            (w, h)
        )
        return "video", writer, None, None

    if ext in IMAGE_EXTS:
        if total_frames == 1:
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            return "single_image", None, None, ext
        else:
            # 多帧输入但 out 是图片后缀，则自动建同名目录保存序列图片
            out_dir = os.path.splitext(out_path)[0]
            os.makedirs(out_dir, exist_ok=True)
            return "image_dir", None, out_dir, ext

    # 没有合法后缀时，按目录保存
    os.makedirs(out_path, exist_ok=True)
    return "image_dir", None, out_path, ".png"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=DEFAULT_VIDEO_PATH, help="视频路径")
    parser.add_argument("--image_dir", default=DEFAULT_IMAGE_DIR, help="图片序列目录")
    parser.add_argument("--image", default=DEFAULT_IMAGE_PATH, help="单张图片路径")
    parser.add_argument("--log_csv", default=DEFAULT_LOG_CSV, help="传感器日志csv")
    parser.add_argument("--template", default=DEFAULT_TEMPLATE_JSON, help="模板json")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_NPZ, help="传感器映射npz")
    parser.add_argument("--out", default=DEFAULT_OUT_VIDEO, help="输出路径（支持图片/视频/目录）")
    parser.add_argument("--search_half_width", type=int, default=DEFAULT_SEARCH_HALF_WIDTH, help="法线方向搜索半宽(px)")
    parser.add_argument("--curve_samples", type=int, default=DEFAULT_CURVE_SAMPLES, help="预测曲线采样点数量")
    parser.add_argument("--temporal_alpha", type=float, default=DEFAULT_TEMPORAL_ALPHA, help="时序低通alpha")
    parser.add_argument("--score_thresh", type=float, default=DEFAULT_SCORE_THRESH, help="法线搜索最低得分")
    parser.add_argument("--show", type=int, default=1 if DEFAULT_SHOW else 0, help="是否实时显示: 1显示, 0不显示")
    args = parser.parse_args()

    if not args.video and not args.image_dir and not args.image:
        raise ValueError("--video、--image_dir、--image 至少提供一个")

    template = load_json(args.template)
    mapping = np.load(args.mapping)
    log_df = pd.read_csv(args.log_csv)
    if "frame_idx" not in log_df.columns:
        raise ValueError("log_csv 必须包含 frame_idx 列")

    prev_ctrl = None

    cap = None
    files = None
    single_image = None

    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise FileNotFoundError(f"无法打开视频: {args.video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_iter = range(total)
        mode = "video"

    elif args.image_dir:
        files = load_frames_from_dir(args.image_dir)
        if not files:
            raise FileNotFoundError(f"目录中没有图片: {args.image_dir}")
        sample = cv2.imread(files[0])
        if sample is None:
            raise FileNotFoundError(f"无法读取图片: {files[0]}")
        h, w = sample.shape[:2]
        fps = 25.0
        total = len(files)
        frame_iter = range(total)
        mode = "image_dir"

    else:
        single_image = cv2.imread(args.image)
        if single_image is None:
            raise FileNotFoundError(f"无法读取图片: {args.image}")
        h, w = single_image.shape[:2]
        fps = 25.0
        total = 1
        frame_iter = range(1)
        mode = "image"

    out_mode, writer, out_dir, out_ext = make_output_writer(args.out, fps, w, h, total)

    for frame_idx in frame_iter:
        if mode == "video":
            ok, frame = cap.read()
            if not ok:
                break
            save_stem = f"{frame_idx:06d}"

        elif mode == "image_dir":
            frame = cv2.imread(files[frame_idx])
            if frame is None:
                continue
            save_stem = os.path.splitext(os.path.basename(files[frame_idx]))[0]

        else:
            frame = single_image.copy()
            save_stem = os.path.splitext(os.path.basename(args.image))[0] if args.image else "image_000000"

        sensor = get_sensor_row(log_df, frame_idx)
        if sensor is None:
            vis = frame.copy()
        else:
            offset_mm = float(sensor["offset_mm"])
            angle_val = float(sensor["angle_val"])
            agss1 = float(sensor["agss1"])
            agss2 = float(sensor["agss2"])

            pred_ctrl = predict_ctrl(mapping, offset_mm, angle_val, agss1, agss2)
            pred_ctrl = lowpass(pred_ctrl, prev_ctrl, alpha=args.temporal_alpha)
            pred_curve = fit_spline_from_ctrl(pred_ctrl, n_samples=args.curve_samples)
            tangent, normal = compute_normals(pred_curve)

            lab, hsv, gray, grad = preprocess_frame(frame)

            obs_pts = []
            residuals = []
            scores = []

            for q, n in zip(pred_curve, normal):
                best_pt, best_t, best_score, _, _ = yellow_score_along_normal(
                    frame, lab, hsv, grad, q, n, half_width=args.search_half_width, step=1.0
                )
                if best_score < args.score_thresh:
                    # 置信度太低时，直接用预测点，避免被噪声带跑
                    best_pt = q.copy()
                    best_t = 0.0
                obs_pts.append(best_pt)
                residuals.append(best_t)
                scores.append(best_score)

            obs_pts = np.array(obs_pts, dtype=np.float32)
            residuals = np.array(residuals, dtype=np.float32)
            residuals = robust_smooth_residuals(residuals, max_jump=8.0, win=5)
            refined_curve = pred_curve + residuals[:, None] * normal

            refined_ctrl = resample_polyline(refined_curve, int(mapping["n_ctrl"][0]))
            refined_ctrl = lowpass(refined_ctrl, pred_ctrl, alpha=args.temporal_alpha)
            final_curve = fit_spline_from_ctrl(refined_ctrl, n_samples=200)

            vis = frame.copy()
            vis = draw_curve(vis, pred_curve, color=(255, 0, 0), thickness=1)
            vis = draw_curve(vis, final_curve, color=(0, 255, 0), thickness=2)
            for p in refined_curve[::max(1, len(refined_curve) // 20)]:
                cv2.circle(vis, tuple(np.rint(p).astype(np.int32)), 2, (0, 255, 255), -1)

            txt1 = f"frame={frame_idx} offset={offset_mm:.1f} angle={angle_val:.6f} agss1={agss1:.1f} agss2={agss2:.1f}"
            txt2 = f"search_half_width={args.search_half_width} score_thresh={args.score_thresh:.2f}"
            cv2.putText(vis, txt1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(vis, txt2, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            prev_ctrl = refined_ctrl.copy()


        if out_mode == "video":
            writer.write(vis)
        elif out_mode == "single_image":
            cv2.imwrite(args.out, vis)
        else:
            out_path = os.path.join(out_dir, f"{save_stem}{out_ext}")
            cv2.imwrite(out_path, vis)


        if bool(args.show):
            cv2.imshow("track_curve", vis)
            if total == 1:
                key = cv2.waitKey(0) & 0xFF
            else:
                key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break

    if writer is not None:
        writer.release()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    print(f"输出完成: {args.out}")


if __name__ == "__main__":
    main()