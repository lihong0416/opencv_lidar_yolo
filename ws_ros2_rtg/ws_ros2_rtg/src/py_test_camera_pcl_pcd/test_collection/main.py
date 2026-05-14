#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, time
from pathlib import Path
import yaml, cv2, numpy as np, open3d as o3d

from StackScanService_final import LidarCameraProjector, LidarPoseBoxEstimatorNoCfg

# ---------- helpers ----------
def _read_pcd(path: Path) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise ValueError(f"Empty pcd: {path}")
    return np.asarray(pcd.points, dtype=np.float32)

def _to_np(x, dt=np.float32) -> np.ndarray:
    # 兼容 list、嵌套 list、以及以空格/逗号分隔的字符串
    if isinstance(x, str):
        xs = [t for t in x.replace("[", " ").replace("]", " ").replace(",", " ").split() if t]
        arr = np.array([float(t) for t in xs], dtype=dt)
        # 猜测形状：9 -> 3x3, 16 -> 4x4, 5/8 -> 1D
        if arr.size == 9:  return arr.reshape(3, 3)
        if arr.size == 16: return arr.reshape(4, 4)
        return arr
    return np.array(x, dtype=dt)

def _maybe_cuda_sync(device_hint):
    """尽量确保 GPU 计时准确：有 CUDA 且设备不是 cpu 时，做一次同步（PyTorch 异步会导致计时偏小）。"""
    try:
        import torch
        use_cuda = (device_hint is None or str(device_hint).lower() != "cpu") and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.synchronize()
    except Exception:
        pass

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser("renew_result() -> get_result()，打印 row_res JSON + timing_ms")
    ap.add_argument("--config", required=True, help="YAML 配置文件路径")
    ap.add_argument("--site",   required=True, help='站点 id，如 "653"')
    ap.add_argument("--sensor", required=True, help='传感器键，如 "C2_L1"')
    ap.add_argument("--img",    required=True, help="图像路径")
    ap.add_argument("--pcd",    required=True, help="PCD 点云路径")
    ap.add_argument("--json",   required=True, help="包含 trolley_pos 的 JSON 路径")
    args = ap.parse_args()

    t_e2e_start = time.perf_counter()

    # 读取配置块
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    blk = cfg["sensors"][str(args.site)][str(args.sensor)]

    # 标定与模型
    K = _to_np(blk["K"]).reshape(3, 3)
    D = _to_np(blk["D"]).reshape(-1)
    T = _to_np(blk["T"]).reshape(4, 4)
    model_path = str(blk["model"])

    # 数据
    img = cv2.imread(args.img, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(args.img)
    H, W = img.shape[:2]

    pts = _read_pcd(Path(args.pcd))
    car = json.loads(Path(args.json).read_text(encoding="utf-8"))
    trolley_pos = float(car["trolley_pos"])  # 必须存在
    plc = {"trolley_pos": trolley_pos}

    # projector
    projector = LidarCameraProjector(T_lidar_to_cam=T, K=K, DIST_COEFFS=D, w=W, h=H)

    # 将可选键（若存在）传给估计器；未提供则使用类默认
    kwargs = {}
    for k in ["cam_height", "trolley_offset", "offset_m", "half_w_m", "half_h_m",
              "min_in", "min_flank", "imgsz", "conf", "device",
              "row_position_reference", "row_match_threshold"]:
        if k in blk:
            kwargs[k] = blk[k]
    # 兼容 kpt-conf / kpt_conf
    if "kpt-conf" in blk:
        kwargs["kpt_conf"] = float(blk["kpt-conf"])
    elif "kpt_conf" in blk:
        kwargs["kpt_conf"] = float(blk["kpt_conf"])

    est = LidarPoseBoxEstimatorNoCfg(projector=projector, model_path=model_path, **kwargs)

    # —— 计时：只测 renew_result + get_result —— #
    device_hint = kwargs.get("device", None)
    _maybe_cuda_sync(device_hint)
    t0 = time.perf_counter()

    est.row_res = {}
    est.renew_result(points=pts, img=img, plc_info=plc)
    row_res = est.get_result()

    _maybe_cuda_sync(device_hint)
    t1 = time.perf_counter()

    # 仅输出一行 JSON
    out = {
        "row_res": row_res,
        "timing_ms": {
            "compute": t1 - t0 ,                     # renew_result + get_result
            "e2e": time.perf_counter() - t_e2e_start # 主程序端到端
        }
    }
    print(json.dumps(out, ensure_ascii=False))

if __name__ == "__main__":
    main()
    #print("iii")
