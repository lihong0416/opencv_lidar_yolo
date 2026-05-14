#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据模板曲线 + 若干标定样本曲线，拟合传感器到控制点偏移的纯算法映射。

建议一个相机单独拟合一份，比如 C22 一份，C23 一份。

CSV列建议如下:
image_path,annotation_json,offset_mm,angle_val,agss1,agss2
/path/to/C22_001.png,/path/to/C22_001.json,21,0.0002380952,876,880
...

用法:
python 02_fit_sensor_mapping.py \
    --template /path/to/template_C22.json \
    --csv /path/to/c22_calib.csv \
    --out /path/to/mapping_C22.npz
"""

import os
import json
import argparse
from typing import List

import numpy as np
import pandas as pd

# =========================
# 固定路径配置（按你的实际路径直接改这里）
# 不想再命令行传参时，直接修改下面这些绝对路径即可运行
# =========================
DEFAULT_TEMPLATE_JSON = r"D:\zhenjue_pro\dynamic_ROI\ROI\C23\template_C23_01.json"  #基准参数
DEFAULT_CALIB_CSV = r"D:\zhenjue_pro\dynamic_ROI\ROI\C23\calib_C23.csv"           #传感器参数
DEFAULT_OUT_NPZ = r"D:\zhenjue_pro\dynamic_ROI\ROI\C23\mapping_C23.npz"          #最终模型
DEFAULT_RIDGE = 1e-3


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", default=DEFAULT_TEMPLATE_JSON, help="模板json路径")
    parser.add_argument("--csv", default=DEFAULT_CALIB_CSV, help="标定样本csv路径")
    parser.add_argument("--out", default=DEFAULT_OUT_NPZ, help="输出npz路径")
    parser.add_argument("--ridge", type=float, default=DEFAULT_RIDGE, help="岭回归正则，避免8组数据过拟合")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    template = load_json(args.template)
    template_ctrl = np.array(template["control_points"], dtype=np.float64)  # [K,2]
    K = template_ctrl.shape[0]

    df = pd.read_csv(args.csv)
    required_cols = ["annotation_json", "offset_mm", "angle_val", "agss1", "agss2"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"csv缺少必要列: {c}")

    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []

    for idx, row in df.iterrows():
        ann = load_json(row["annotation_json"])
        ctrl = np.array(ann["control_points"], dtype=np.float64)
        if ctrl.shape != template_ctrl.shape:
            raise ValueError(f"第{idx}条样本控制点数不一致, got {ctrl.shape}, expect {template_ctrl.shape}")
        delta = (ctrl - template_ctrl).reshape(-1)  # [K*2]
        feat = build_features(row["offset_mm"], row["angle_val"], row["agss1"], row["agss2"])
        X_list.append(feat)
        Y_list.append(delta)

    X = np.stack(X_list, axis=0)  # [N,F]
    Y = np.stack(Y_list, axis=0)  # [N,D]

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-9] = 1.0
    Xn = (X - mean) / std
    Xn[:, 0] = 1.0  # 常数项不归一化

    F = Xn.shape[1]
    D = Y.shape[1]
    lam = float(args.ridge)

    A = Xn.T @ Xn + lam * np.eye(F, dtype=np.float64)
    B = Xn.T @ Y
    W = np.linalg.solve(A, B)  # [F,D]

    pred = Xn @ W
    rmse = np.sqrt(np.mean((pred - Y) ** 2, axis=0)).reshape(K, 2)

    np.savez(
        args.out,
        W=W,
        mean=mean,
        std=std,
        template_ctrl=template_ctrl,
        n_ctrl=np.array([K], dtype=np.int32),
        feature_dim=np.array([F], dtype=np.int32),
        per_point_rmse=rmse,
    )

    print(f"映射已保存: {args.out}")
    print(f"样本数: {len(df)}")
    print("每个控制点的RMSE(px):")
    for i in range(K):
        print(f"  ctrl[{i:02d}] -> dx_rmse={rmse[i,0]:.3f}, dy_rmse={rmse[i,1]:.3f}")


if __name__ == "__main__":
    main()
