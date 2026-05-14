from os import path
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from algorithms_package.configs.algl_config_base import SideSafetyLiftLidarConfig


def crop_aabb(xyz: np.ndarray, roi_min: np.ndarray, roi_max: np.ndarray) -> np.ndarray:
    if xyz.size == 0:
        return xyz
    m = (
        (xyz[:, 0] >= roi_min[0]) & (xyz[:, 0] <= roi_max[0]) &
        (xyz[:, 1] >= roi_min[1]) & (xyz[:, 1] <= roi_max[1]) &
        (xyz[:, 2] >= roi_min[2]) & (xyz[:, 2] <= roi_max[2])
    )
    return xyz[m]

def apply_extrinsic_xyz(xyz: np.ndarray, T: np.ndarray) -> np.ndarray:
    """
    xyz: (N,3)
    T:   (4,4)  齐次变换
    return: (N,3) transformed
    """
    if xyz.size == 0:
        return xyz
    if T.shape != (4, 4):
        raise ValueError(f"EXTRINSIC_4x4 must be (4,4), got {T.shape}")

    # (N,4)
    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    xyz1 = np.concatenate([xyz.astype(np.float64), ones], axis=1)
    out = (xyz1 @ T.T)[:, :3]
    return out
    

def build_bins_and_counts(
    v: np.ndarray,
    v_floor: float,     # 起点：最低高度（z_min）
    v_ceiling: float,   # 终点：最高高度（z_max）
    bin_size: float,
    max_bins: int,
) -> Tuple[List[Tuple[float, float]], List[int]]:
    """
    bottom-up: 从 v_floor 往上，每 bin_size 一个窗口，直到 v_ceiling
    edges: [(bot, top), ...] 由低到高
    counts: 每个窗口内点数
    """
    edges: List[Tuple[float, float]] = []
    counts: List[int] = []

    cur_bot = float(v_floor)
    v_ceiling = float(v_ceiling)
    bin_size = float(bin_size)

    for _ in range(int(max_bins)):
        cur_top = cur_bot + bin_size

        # 到顶了就停止（允许最后一个 bin 超过一点点 ceiling）
        if cur_bot > v_ceiling + 1e-9:
            break

        cnt = int(np.count_nonzero((v >= cur_bot) & (v <= cur_top)))
        edges.append((cur_bot, cur_top))
        counts.append(cnt)

        cur_bot = cur_top

    return edges, counts


def detect_lift_and_prev_bin_median(
    z: np.ndarray,
    bin_edges: List[Tuple[float, float]],
    counts: List[int],
    *,
    count_thr: int,
    consecutive_bins: int,
) -> Tuple[int, float]:
    """
    - 保留 lifted=0/1 状态
    - 若检测到连续空窗（cnt < thr 连续 consecutive_bins 个）
        lifted=1
        lift_height = 空窗起始 bin 前一个 bin 内 z 的中值
      否则：
        lifted=0
        lift_height=0.0

    返回：(lifted, lift_height)
    """
    if z.size == 0 or len(bin_edges) == 0 or len(counts) == 0:
        return 0, 0.0

    thr = int(count_thr)
    k = int(consecutive_bins)

    empty_run = 0
    start_bin: Optional[int] = None

    # 沿用你原来的判定：cnt < thr 算空
    for i, cnt in enumerate(counts):
        if cnt < thr:
            empty_run += 1
            if empty_run >= k:
                start_bin = i - k + 1
                break
        else:
            empty_run = 0

    if start_bin is None:
        return 0, 0.0

    prev_bin = start_bin - 1
    if prev_bin < 0:
        # 空窗从第0个bin开始，没有“之前bin”
        return 1, 0.0

    bot, top = bin_edges[prev_bin]
    m = (z >= bot) & (z <= top)
    if not np.any(m):
        return 1, 0.0

    lift_height = float(np.median(z[m]))
    return 1, lift_height


def save_hist_figure(
    fig_path: Path,
    z: np.ndarray,
    bin_edges: List[Tuple[float, float]],
    lifted: int,
    lift_height: float,
    *,
    hist_bins: int,
    max_draw_bins: int,
    roi_n: int,
) -> None:
    if z.size == 0:
        return

    fig_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.hist(z, bins=int(hist_bins))
    plt.xlabel("Z (height)")
    plt.ylabel("count")
    # 替换成你要的高度值
    plt.title(f"{fig_path.stem} | lifted={lifted} | lift_height={lift_height:.3f} | ROI_N={roi_n}")

    # 画窗口边界线（从低到高的 top）
    draw_n = min(len(bin_edges), int(max_draw_bins))
    for i in range(draw_n):
        _, top = bin_edges[i]
        plt.axvline(top, linewidth=1)

    plt.tight_layout()
    plt.savefig(str(fig_path), dpi=200)
    plt.close()


def process_one_frame(
    xyz: np.ndarray,
    cfg: SideSafetyLiftLidarConfig,
    roi_min: np.ndarray,
    roi_max: np.ndarray,
) -> Tuple[int, np.ndarray, float, List[int]]:
    """
    返回值改为：
    (lifted: 0/1, pts_roi, lift_height, counts)

    原来的 bin_edges 被 lift_height 替换（你要求的“高度”）
    """
    if cfg.EXTRINSIC is not None:
        T = np.asarray(cfg.EXTRINSIC, dtype=np.float64)
        xyz = apply_extrinsic_xyz(xyz, T)
    pts = crop_aabb(xyz, roi_min, roi_max)
    if pts.shape[0] == 0:
        return 0, pts, 0.0, []

    z = pts[:, 2]  # 高度轴固定为 Z

    z_min = float(np.min(z))
    z_max = float(roi_max[2])

    bin_edges, counts = build_bins_and_counts(
        v=z,
        v_floor=z_min,
        v_ceiling=z_max,
        bin_size=float(cfg.BIN_SIZE_M),
        max_bins=int(cfg.MAX_BINS_SCAN),
    )

    #得到 lifted(0/1) + lift_height
    lifted, lift_height = detect_lift_and_prev_bin_median(
        z=z,
        bin_edges=bin_edges,
        counts=counts,
        count_thr=int(cfg.COUNT_THR),
        consecutive_bins=int(cfg.CONSECUTIVE_BINS),
    )

    return lifted, pts, lift_height, counts


def lift_detect(
    lider_id,
    pts: np.ndarray,
    cfg: SideSafetyLiftLidarConfig,
    hist_bins: Optional[int],
    max_draw_bins: Optional[int],
    is_save_fig: bool,
    figs_dir: str
):
    roi_pts = np.stack([cfg.LL_FRONT, cfg.LL_BACK, cfg.RU_FRONT, cfg.RU_BACK], axis=0)
    roi_min = np.min(roi_pts, axis=0)
    roi_max = np.max(roi_pts, axis=0)

    hist_bins = int(cfg.HIST_BINS if hist_bins is None else hist_bins)
    max_draw_bins = int(cfg.MAX_DRAW_BINS if max_draw_bins is None else max_draw_bins)

    # 第三个返回值变成 lift_height（高度中值 or 0）
    lifted, pts_roi, lift_height, counts = process_one_frame(pts, cfg, roi_min, roi_max)

    if is_save_fig:
        z = pts_roi[:, 2] if pts_roi.shape[0] else np.array([], dtype=np.float64)

        # 画图仍需要 bin_edges 来画边界线，所以这里重新构建一次（只用于画图）
        # ——不影响你返回值已经替换为 lift_height 的要求
        if z.size > 0:
            z_min = float(np.min(z))
            z_max = float(roi_max[2])
            bin_edges, _ = build_bins_and_counts(
                v=z,
                v_floor=z_min,
                v_ceiling=z_max,
                bin_size=float(cfg.BIN_SIZE_M),
                max_bins=int(cfg.MAX_BINS_SCAN),
            )
        else:
            bin_edges = []

        fig_path = Path(figs_dir) / f"{lider_id}_zhist.png"
        save_hist_figure(
            fig_path=fig_path,
            z=z,
            bin_edges=bin_edges,
            lifted=lifted,
            lift_height=float(lift_height),
            hist_bins=hist_bins,
            max_draw_bins=max_draw_bins,
            roi_n=int(pts_roi.shape[0]),
        )

    #返回结构保持 4 个
    return lifted, pts_roi, lift_height, counts
