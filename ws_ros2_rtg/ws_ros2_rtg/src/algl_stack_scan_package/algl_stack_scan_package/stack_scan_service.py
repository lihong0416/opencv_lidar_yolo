import array
import logging
from pathlib import Path
from multiprocessing.managers import DictProxy
from multiprocessing.synchronize import Event
import traceback
import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import Optional
import multiprocessing as mp
from typing import Dict, Any
import queue
import time
from typing import Optional
from ultralytics import YOLO
from datetime import datetime
import json
from matplotlib.patches import Rectangle
import os
import sys
from algorithms_package.configs.algl_config_base import StackScanSensorConfig
import builtins
import logging
from logging.handlers import TimedRotatingFileHandler
from datetime import datetime

# --- 优化：业务日志器配置 (与节点侧共用同一个文件) ---回退使用
_BUSINESS_LOG_PATH = os.environ.get("STACK_SCAN_BUSINESS_LOG", "/home/dnt/ws_ros2_rtg/node_logs/algl_stack_scan_node/stack_scan_business.log")
os.makedirs(os.path.dirname(_BUSINESS_LOG_PATH), exist_ok=True)

# 动态生成带日期的文件名
base_path = Path(_BUSINESS_LOG_PATH)
log_dir = base_path.parent
log_stem = base_path.stem  # e.g. "stack_scan_business"
log_ext = base_path.suffix # e.g. ".log"

_business_logger = logging.getLogger("stack_scan_business")
_business_logger.propagate = False
_business_logger.setLevel(logging.INFO)
if not _business_logger.handlers:
    # 每天午夜切割，保留 30 天
    _fh = TimedRotatingFileHandler(
        _BUSINESS_LOG_PATH,
        when="midnight",
        interval=1,
        backupCount=30,
        encoding="utf-8"
    )
    # 修改 namer 让后缀插入到 .log 之前
    _fh.namer = lambda name: f"{os.path.splitext(name.rsplit('.', 1)[0])[0]}.{name.rsplit('.', 1)[1]}{os.path.splitext(name.rsplit('.', 1)[0])[1]}"
    _formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    _fh.setFormatter(_formatter)
    _business_logger.addHandler(_fh)

# service 侧终端打印开关：
# 1/true/on/yes -> 终端+日志
# 0/false/off/no -> 仅日志
_SERVICE_PRINT_TO_CONSOLE = os.environ.get("STACK_SCAN_SERVICE_PRINT_TO_CONSOLE", "1").strip().lower() in {"1", "true", "on", "yes"}

_original_print = builtins.print
# 移除原有的 _LOG_PATH 拦截器逻辑，改为直接调用 logger
def _log_print(*args, **kwargs):
    # 依然在控制台打印
    if _SERVICE_PRINT_TO_CONSOLE:
        _original_print(*args, **kwargs)
    try:
        # 记录到业务日志器 (它会自动处理时间戳和文件写入)
        line = " ".join(str(a) for a in args)
        _business_logger.info(line)
    except Exception:
        pass

# 仅覆盖本模块内 print，不影响其他模块
# 注意：不覆盖模块内 print，避免影响既有输出条件

def _conditional_log(msg: str, do_log: bool = False):
    """
    条件性日志输出：
    - do_log=True: 写入业务日志；终端是否输出由开关控制
    - do_log=False: 不输出
    """
    if do_log:
        _log_print(msg)

class LidarCameraProjector:
    """
    负责：去畸变、雷达到相机系变换、投影，以及点云在图像上的可视化。
    """

    def __init__(
            self,
            K: np.ndarray,
            DIST_COEFFS: np.ndarray,
            w: int,
            h: int,
    ):
        self.K = np.asarray(K, dtype=np.float32)
        self.DIST_COEFFS = np.asarray(DIST_COEFFS, dtype=np.float32)
        self.w = int(w)
        self.h = int(h)

        # 去畸变用的新相机矩阵与映射表
        self.new_K, _ = cv2.getOptimalNewCameraMatrix(self.K, self.DIST_COEFFS, (self.w, self.h), alpha=0)
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K,
            self.DIST_COEFFS,
            np.eye(3, dtype=np.float32),
            self.new_K,
            (self.w, self.h),
            cv2.CV_32FC1,
        )

    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        return cv2.remap(image, self.map1, self.map2, cv2.INTER_LINEAR)

    @staticmethod
    def _transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32)
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])  # N x 4
        pts_cam = (T @ pts_h.T).T  # N x 4
        return pts_cam[:, :3]

    def pixel_to_camera(self, u, v, z):
        # 与 undistort + new_K 保持一致
        fx = self.new_K[0, 0]
        fy = self.new_K[1, 1]
        cx = self.new_K[0, 2]
        cy = self.new_K[1, 2]
        X = (u - cx) * z / fx
        Y = (v - cy) * z / fy
        Z = z
        return np.array([X, Y, Z], dtype=float)


class LidarPoseBoxEstimatorNoCfg:
    """
	    - YOLOv8-Pose：关键点有效 + 中轴命中
    - 20/40 判别（宽高比接近 2.5/5.0，仅标注）
	    - H_center：由框内点 Z 中位得到（cam_height - Z_med）
	    - 层数：floor((H_center + 0.2)/2.6)，不设上限；H_center<=0 → 0
    - 左右高度：以箱体像素左右边界在 z_plane(=Z_med) 处反投得到 X 边界，
                再各自 ±offset_m 处取 (X,Y) 窗口统计 Z 中位 → H_left/H_right；
	                若窗口点数 < min_flank，则返回 None（不再回退到中心高度）
	    - 行匹配：row 从 0 开始
    """

    # ---------- 初始化 ----------
    def __init__(
            self,
            projector: LidarCameraProjector,
            model_path: str,
            Extra_Change: np.ndarray,
            *,
            cam_height: float = 24.3,
            trolley_offset: float = 3.94,
            gantry_pos: float = 2.20,
            row_position_reference: Optional[np.ndarray] = None,
            row_match_threshold: float = 30.0,
            x_center_world: float = 0.0,
            world_bias: float = 0.0,
            empty_height: float = 23.0,
            h_side: float = 0.0,
            spread_max: float = 1.0,
            # 左右采样窗口参数
            offset_m: float = 3.0,
            half_w_m: float = 1.0,
            min_flank: int = 10,
            # 其他
            min_in: int = 30,
            imgsz: int = 640,
            conf: float = 0.25,
            kpt_conf: float = 0.5,
            row_center_offset: float = 1.0,
            lane_width_m: float = 1.0,
            mid_band_width_pix: Optional[int] = None,  # 中间带总宽（像素），优先级更高
	            mid_band_width_ratio: float = 0.24,  # 或者用图像宽比例（比如 24%）
            device: str = "cuda:0",
            # —— 连通域/替换参数 ——
            cc_dy: float = 0.01,  # Y方向栅格(米)
            cc_dz: float = 0.01,  # Z'方向栅格(米), Z' = CAM_HEIGHT - Z
            cc_morph_close: int = 1,  # 形态学闭操作次数
            cc_min_pts: int = 120,  # 最小连通域像素数门槛
            cc_lane_min_m: float = 2.5,  # 车道宽(Y跨度)下限
            cc_lane_max_m: float = 3.0,  # 车道宽(Y跨度)上限
            cc_max_candidates: int = 8,  # 最多保留多少个候选
            cc_max_replace_delta: float = 0.8,  # 替换时允许与原trolley差的最大距离(米)
            # 新增：相机 ID，用于区分输出文件名
            cam_id: str = "unknown",
            # 新增：是否保存可视化图片（默认关闭，避免频繁写文件）
            debug_picture: bool = True,
    ):

        self.proj = projector
        self._yolo = YOLO(str(model_path))
        self.cam_id = str(cam_id) # 记录相机 ID
        self.debug_picture = bool(debug_picture)  # 记录是否保存可视化图片
        self.row_center_offset = float(row_center_offset)
        self.Gantry_Pos = float(gantry_pos)
        self.SLOT_LENGTHS_M = {"20f": 6.06, "40f": 12.19, "45f": 13.72}
        self.CAM_HEIGHT = float(cam_height)
        self.X_Center_World = float(x_center_world)
        self.World_Bias = float(world_bias)
        self.Empty_Height = float(empty_height)
        self.H_Side = float(h_side)
        self.Spread_Max = float(spread_max)
        self.TROLLEY_OFFSET = float(trolley_offset)
        self.ROW_POSITION_REFERENCE = (
            np.array(row_position_reference, dtype=np.float32)
            if row_position_reference is not None
            else np.array([0.54, 3.51, 6.47, 9.28, 12.03, 14.91, 17.87], dtype=np.float32)
        )
        self.ROW_MATCH_THRESHOLD = float(row_match_threshold)
        self.LANE_WIDTH_M = float(lane_width_m)
        # 判别条带
        self.MID_BAND_W_PIX = (int(mid_band_width_pix) if mid_band_width_pix is not None else None)
        self.MID_BAND_W_RATIO = float(mid_band_width_ratio)
        # 左右采样窗口
        self.OFFSET_M = float(offset_m)
        self.HALF_W_M = float(half_w_m)
        self.MIN_FLANK = int(min_flank)
        # 额外调整外参
        self.Extra_Change = np.asarray(Extra_Change, dtype=np.float32)
        # 其他
        self.MIN_IN = int(min_in)
        self.IMGSZ = int(imgsz)
        self.CONF = float(conf)
        self.KPT_CONF = float(kpt_conf)
        self.DEVICE = device
        self.KPT_ORDER = ["lu", "ru", "rd", "ld"]
        self.KPT_IDX = {name: i for i, name in enumerate(self.KPT_ORDER)}
        self.row_res = {}
        # 这些参数可以传入, 目前没有传入，用于形态学的分析
        self.CC_DY = float(cc_dy)
        self.CC_DZ = float(cc_dz)
        self.CC_MORPH_CLOSE = int(cc_morph_close)
        self.CC_MIN_PTS = int(cc_min_pts)
        self.CC_LANE_MIN = float(cc_lane_min_m)
        self.CC_LANE_MAX = float(cc_lane_max_m)
        self.CC_MAX_CAND = int(cc_max_candidates)
        self.CC_MAX_DELTA = float(cc_max_replace_delta)
        # 在双相机/多帧情况下，避免某帧未看到 20 尺而误将同排判为空排，增加一个简单的TTL策略
        # 键：行号  值：剩余帧数；>0 表示该排在最近若干帧内被20尺占用，空排应跳过
        self._dual20_row_ttl: dict[int, int] = {}
        self.DUAL20_TTL_FRAMES: int = 2  # 可调：保持帧数
        # 当旧值与新值同为 D20f，仅当 new_h 高于 old_h 至少该阈值时才覆盖（抑制双相机交替抖动）
        self.D20_UPDATE_TOL: float = 0.3

    # ---------- 基础工具 ----------
    @staticmethod
    def robust_median(a: np.ndarray) -> float:
        if a.size == 0:
            return float("nan")
        q1, q3 = np.percentile(a, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 1.0 * iqr, q3 + 1.0 * iqr
        sel = (a >= lo) & (a <= hi)
        if sel.any():
            a = a[sel]
        return float(np.median(a))

    @staticmethod
    def classify_20_40_45_by_ratio(box_xyxy):
        """
        20/40/45 尺寸粗判（按像素 w/h 最近邻）。返回:
          (label, ratio, confidence_like, is_ambiguous)
        """
        x1, y1, x2, y2 = map(float, box_xyxy)
        w = max(1.0, abs(x2 - x1))
        h = max(1.0, abs(y2 - y1))
        ratio = w / h

        # 经验值，可按数据微调
        expected = {"20f": 2.50, "40f": 5.00, "45f": 5.64}
        diffs = {k: abs(ratio - v) for k, v in expected.items()}
        label = min(diffs, key=diffs.get)
        d = diffs[label]

        # 伪“置信度”：差得越小越高；并给个二义性提示
        # 两个最近值相差很小就标为 ambiguous
        sorted_d = sorted(diffs.values())
        amb = len(sorted_d) >= 2 and (sorted_d[1] - sorted_d[0]) < 0.15  # 0.15 可调
        conf_like = max(0.0, 1.0 - d / 1.0)  # 1.0 是一个尺度超参，可改

        return label, float(ratio), float(conf_like), bool(amb)

    @staticmethod
    def midline_hits_box_xrange(box_xyxy, mid_x: float) -> bool:
        x1, _, x2, _ = map(float, box_xyxy)
        xmin, xmax = min(x1, x2), max(x1, x2)
        return (mid_x >= xmin) and (mid_x <= xmax)

    def _convert_pos(self, pos_cam_xyz: np.ndarray, trolley_pos: float, T_matrix: np.ndarray, Gantry_Pos: float, do_log: bool = False):
        """
        相机坐标系到大车坐标系
        """
        x_cam_raw, y_cam_raw, z_cam_raw = float(pos_cam_xyz[0]), float(pos_cam_xyz[1]), float(pos_cam_xyz[2])

        # region临时加的外参转换,稍微调整一下角度
        point_h = np.array([x_cam_raw, y_cam_raw, z_cam_raw, 1.0], dtype=np.float64)
        gantry_pos = Gantry_Pos
        T = T_matrix
        transformed_h = T @ point_h
        x_cam, y_cam, z_cam = transformed_h[:3]
        gantry_direction_pos = -x_cam + gantry_pos
        trolley_direction_pos = float(trolley_pos) - y_cam + self.TROLLEY_OFFSET - 1
        height = self.CAM_HEIGHT - z_cam
        try:
            if do_log:
                # print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [convert_pos] "
                print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [位置转换] "  # 英文日志替换为中文
                      f"base_trolley={float(trolley_pos):.3f} y_cam={float(y_cam):.3f} "
                      f"T_OFFSET={float(self.TROLLEY_OFFSET):.3f} extra_bias=-1.000 "
                      f"=> trolley_dir={float(trolley_direction_pos):.3f} "
                      f"gantry_dir={float(gantry_direction_pos):.3f} height={float(height):.3f}")
        except Exception:
            pass

        return gantry_direction_pos, trolley_direction_pos, height

    def _get_row_index(self, trolley_pos_val: float, do_log: bool = False):
        """
        判断行序号
        """
        distances = np.abs(self.ROW_POSITION_REFERENCE - float(trolley_pos_val))
        min_idx = int(np.argmin(distances))
        try:
            if do_log:
                # print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [row_match] "
                print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [排匹配] "  # 英文日志替换为中文
                      f"trolley={float(trolley_pos_val):.3f} "
                      f"refs={list(map(lambda x: float(x), self.ROW_POSITION_REFERENCE))} "
                      f"dists={distances.tolist()} min_idx={min_idx} "
                      f"min_dist={float(distances[min_idx]):.3f} thr={float(self.ROW_MATCH_THRESHOLD):.3f}")
        except Exception:
            pass
        if distances[min_idx] <= float(self.ROW_MATCH_THRESHOLD):
            return min_idx
        else:
            try:
                if do_log:
                    # print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [row_match_reject] "
                    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [排匹配拒绝] "  # 英文日志替换为中文
                          f"trolley={float(trolley_pos_val):.3f} min_idx={min_idx} "
                          f"min_dist={float(distances[min_idx]):.3f} thr={float(self.ROW_MATCH_THRESHOLD):.3f}")
            except Exception:
                pass
            return -1

    def _project_points_from_cam(self, points_cam: np.ndarray):
        pts = np.asarray(points_cam, dtype=np.float32)
        if pts.size == 0:
            return pts.reshape(-1, 3), np.empty((0, 2), np.float32), np.zeros((0,), dtype=bool)

        K = self.proj.new_K
        w, h = self.proj.w, self.proj.h
        proj, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, np.zeros(5))
        uv = proj.reshape(-1, 2)
        valid = (pts[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return pts, uv, valid

	    # ---------- 层数（floor((h+0.2)/2.6)） ----------
    @staticmethod
    def tiers_from_hcenter(h_center: float) -> int:
        if not np.isfinite(h_center) or h_center <= 0:
            return 0
        return int(np.floor((h_center + 0.2) / 2.6))

    @staticmethod
    def check_empty_row(
            points: np.ndarray,
            trolley_pose: float,
            trolley_offset: float = 3.94,
            *,
            slot_size: str = "40f",
            lane_width_m: float = 1.8,
            x_center_world: float = 0.0,
            min_pts: int = 30,
            spread_max: float = 1.0,          # 仍保留入参，但本版“空排判定”不再依赖 spread_max
            debug_print: bool = False,
            row_center_offset: float = 0.0,
            cam_height: float = 24.3,
            ROW_POSITION_REFERENCE=None,

            # === 新逻辑相关参数 ===
	        empty_height: float | None = None,   # 用它定义“地面点”：Zc > empty_height 视为地面
            ground_ratio_thr: float = 0.7,       # 80% 以上地面点 => 判空排的前置条件
            intrusion_z_diff_thr: float = 1.5,   # 异常点中位数与地面中位数差 > 1m => 冲突
            intrusion_cnt_thr: int = 20,         # 异常点数量门限（你原来的参数名保留）
            current_ground_ratio_thr: float = 0.3,  # 小车正对应排考虑的地面点阈值
            current_match_window_m: float = 0.1,    # 判断“小车正对应排”的位置容差（米）
            occupied_rows_20f: set | None = None,   # 新增：双20场景下，已检测到20尺的一侧所在排集合，禁止判空
    ) -> tuple[list, dict]:
        """
        输出保持一致： (out_rows, conflict_map)

	        out_rows: list[dict|None], 长度=6（第1..6排）
        - dict: {"row_index": i, "z_med_center": float, "h_center": float}   # 仅当判定为空排时输出
        - None: 其他所有情况（包括非空、点数不足、冲突等）都不输出空排

        conflict_map: {1..6: {"conflict_state": 1/2, "conflict_height": float|None}}
        - conflict_state=2 表示该排发生“空排入侵/冲突”
	        - conflict_height 使用“异常点中位数”换算的高度：cam_height - z_med_abnormal
        """

        # --- 统一返回结构 ---
        conflict_map: dict[int, dict] = {
            i: {"conflict_state": 1, "conflict_height": None} for i in range(1, 7)
        }
        if points is None or (isinstance(points, np.ndarray) and points.size == 0):
            return [None] * 6, conflict_map

        if ROW_POSITION_REFERENCE is None:
            ROW_POSITION_REFERENCE = np.array([0.54, 3.51, 6.47, 9.28, 12.03, 14.91, 17.87], dtype=np.float32)
        else:
            ROW_POSITION_REFERENCE = np.asarray(ROW_POSITION_REFERENCE, dtype=np.float32)

        # ✅ 必须提供 empty_height 才能定义”地面点”
        # 没给就无法按你这套逻辑判空排：直接全 None，但 conflict_map 仍返回
        if empty_height is None:
            # _conditional_log("[check_empty_row] empty_height is None -> cannot judge ground ratio, return all None", debug_print)
            _conditional_log("[空排检测] empty_height为空 -> 无法判断地面比例，全部返回None", debug_print)  # 英文日志替换为中文
            return [None] * 6, conflict_map

        SLOT_LENGTHS_M = {"20f": 6.06, "40f": 12.19, "45f": 13.72}
        L_m = float(SLOT_LENGTHS_M.get(str(slot_size).lower(), 12.19))
        half_L = L_m * 0.5

        Xc, Yc, Zc = points[:, 0], points[:, 1], points[:, 2]
        Xw = -Xc
        Yw = float(trolley_pose) - Yc + float(trolley_offset)

        row_centers_world = ROW_POSITION_REFERENCE + float(row_center_offset)

        _conditional_log(
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [check_empty_row] trolley_pose(小车位置)={float(trolley_pose):.3f}",
            debug_print
        )

        out_rows = [None] * 6
        expand_w = 0.3  # 左右各扩 30cm（你之前这里写的是 0.3）
        half_w = float(lane_width_m) * 0.5 + float(expand_w)

        for i in range(1, 7):
            try:
                yc = float(row_centers_world[i])

                xw_left = float(x_center_world - half_L)
                xw_right = float(x_center_world + half_L)

                core_mask = (
                        (Xw >= xw_left) & (Xw <= xw_right) &
                        (Yw >= (yc - half_w)) & (Yw <= (yc + half_w))
                )

                Zc_core = Zc[core_mask]
                if Zc_core.size > 0:
                    Zc_core = Zc_core[np.isfinite(Zc_core)]
                    # 新增：按你的现场约束过滤异常低Z点，避免<4m的离群值干扰空排比例与侵入判定
                    # 原逻辑（注释保留）：仅做 isfinite 过滤，不做Z下限过滤
                    # Zc_core = Zc_core[np.isfinite(Zc_core)]
                    Zc_core = Zc_core[Zc_core >= 4.0]

                N = int(Zc_core.size)
                if N < int(min_pts):
                    _conditional_log(
                        f"[check_empty_row] row={i}: N={N} < min_pts={min_pts} -> Reject (点数不足，不判定为空排)",
                        debug_print
                    )
                    out_rows[i - 1] = None
                    continue

                # -----------------------------
                # ✅ 新空排逻辑
                # 1) 先判“地面点比例”是否 >= 80%
	                #    地面点定义：Zc > empty_height
                # -----------------------------
                ground_mask = (Zc_core > float(empty_height))
                n_ground = int(np.count_nonzero(ground_mask))
                ground_ratio = (n_ground / max(1, N))

                _conditional_log(
                    f"[check_empty_row] row={i}: N={N}, ground_ratio={ground_ratio:.3f}, spread={float(np.max(Zc_core)) - float(np.min(Zc_core)):.3f}",
                    debug_print
                )

                # 新增：双20场景占用阻止空排
                try:
                    if str(slot_size).lower() == "40f" and occupied_rows_20f is not None and (int(i) in occupied_rows_20f):
                        # _conditional_log(f"[check_empty_row][skip_for_dual20] row={i} occupied_by_20f -> not empty", debug_print)
                        _conditional_log(f"[空排检测][因双20尺跳过] row={i} 被20尺箱占据 -> 非空", debug_print)  # 英文日志替换为中文
                        out_rows[i - 1] = None
                        continue
                except Exception:
                    pass

                # 正常情况使用0.8阈值，但对于小车正对的排使用额外的比例阈值，或者小车在第0排位置时，第1排的空排检测也放宽阈值
                eff_thr = float(ground_ratio_thr)
                is_close = False
                try:
                    is_close = abs(float(trolley_pose) - float(yc)) <= float(current_match_window_m)
                    if is_close:
                        eff_thr = float(current_ground_ratio_thr)
                    # 额外放宽：小车位于“第0排”位置（0.54）时，将第1排视为对位放宽
                    if (not is_close) and int(i) == 1:
                        if abs(float(trolley_pose) - 0.54) <= float(current_match_window_m):
                            is_close = True
                            eff_thr = float(current_ground_ratio_thr)
                except Exception:
                    is_close = False
                
                if ground_ratio < eff_thr:
                    _conditional_log(
                        f"[check_empty_row] row={i}: ground_ratio={ground_ratio:.3f} < eff_thr={eff_thr:.3f} -> Reject (地面点比例不足，不判定为空排)",
                        debug_print
                    )
                    out_rows[i - 1] = None
                    continue

                # 到这里：满足“空排候选”
                z_med_ground = float(np.median(Zc_core[ground_mask]))
                h_ground = float(cam_height) - z_med_ground

                if is_close:
                    out_rows[i - 1] = {
                        "row_index": int(i),
                        "z_med_center": float(z_med_ground),
                        "h_center": float(h_ground),
                    }
                    _conditional_log(
                        f"[check_empty_row][EMPTY] row={i}: "
                        f"z_med_ground={z_med_ground:.3f}, h_ground={h_ground:.3f}, "
                        f"n_ground={n_ground}/{N} (direct)",
                        debug_print
                    )
                    continue

                # -----------------------------
                # 2) 再看剩下的 20% “异常点”
                #    - 取异常点中位数
                #    - 与地面冲突(conflict)中位数差值 > 1m 且 异常点数 >= intrusion_cnt_thr
                #      => 
                # -----------------------------
                abnormal = Zc_core[~ground_mask]
                n_abn = int(abnormal.size)

                if n_abn >= int(intrusion_cnt_thr):
                    z_min = float(min(abnormal))
                    z_diff = abs(z_min - z_med_ground)

                    if z_diff > float(intrusion_z_diff_thr):
                        # ✅ 发生冲突：不输出空排，但记录 conflict_map
                        conflict_map[int(i)]["conflict_state"] = 2
                        conflict_map[int(i)]["conflict_height"] = float(cam_height) - float(z_min)

                        _conditional_log(
                            f"[check_empty_row][INTRUSION] row={i}: "
                            f"n_abn={n_abn}, z_min={z_min:.3f}, "
                            f"z_med_ground={z_med_ground:.3f}, z_diff={z_diff:.3f} > {intrusion_z_diff_thr} (检测到异常点/冲突，不判定为空排)",
                            debug_print
                        )
                        out_rows[i - 1] = None
                        continue
                    else:
                        _conditional_log(
                            f"[check_empty_row] row={i}: n_abn={n_abn}, z_diff={z_diff:.3f} <= {intrusion_z_diff_thr} (异常点不足以判定为冲突)",
                            debug_print
                        )

                # -----------------------------
	                # ✅ 3) 既满足空排（80%地面）且不满足冲突条件 -> 输出空排结果
                #    注意：你要求“其他所有情况都不返回空排”
                # -----------------------------
                out_rows[i - 1] = {
                    "row_index": int(i),
                    "z_med_center": float(z_med_ground),  # 用地面点中位数作为空排”中心”统计
                    "h_center": float(h_ground),
                }

                _conditional_log(
                    f"[check_empty_row][EMPTY_CONFIRMED] row={i}: "
                    f"z_med_ground={z_med_ground:.3f}, h_ground={h_ground:.3f}, "
                    f"n_ground={n_ground}/{N}, ground_ratio={ground_ratio:.3f} (判定为空排，且无冲突入侵)",
                    debug_print
                )

            except Exception as e:
                # _conditional_log(f"[check_empty_row][EXCEPTION] row={i}: {type(e).__name__}: {e}", debug_print)
                _conditional_log(f"[空排检测][异常] row={i}: {type(e).__name__}: {e}", debug_print)  # 英文日志替换为中文
                out_rows[i - 1] = None

        return out_rows, conflict_map


    def _is_box_complete(self, kxy, kcf) -> bool:
        if kxy is None or len(kxy) < 4:
            return False

        def ok(label):
            idx = self.KPT_IDX.get(label)
            if idx is None or idx >= len(kxy):
                return False
            x, y = float(kxy[idx][0]), float(kxy[idx][1])
            if x == 0.0 and y == 0.0:
                return False
            if kcf is not None and len(kcf) > idx and float(kcf[idx]) < float(self.KPT_CONF):
                return False
            return True

        return ok("lu") and ok("ru") and ok("rd") and ok("ld")

    def _normalize_slot_size(self, slot_size) -> tuple[str, float]:
        """
	        输入可以是 20/40/45（int或str），或 '20f'/'40f'/'45f'。
        返回: (规范化后的标签, 槽长L_m)
        """
        tag = None
	        # 数字直传：20/40/45
        if isinstance(slot_size, (int, float)):
            n = int(round(float(slot_size)))
            if n in (20, 40, 45):
                tag = f"{n}f"
        else:
            # 字符串：'20'/'40'/'45' 或 '20f'/'40f'/'45f'（大小写不敏感）
            s = str(slot_size).strip().lower().replace("ft", "f")
            if s in ("20", "20f"):
                tag = "20f"
            elif s in ("40", "40f"):
                tag = "40f"
            elif s in ("45", "45f"):
                tag = "45f"

        if tag is None:
            tag = "40f"  # 默认 40 尺寸
        return tag, float(self.SLOT_LENGTHS_M[tag])

    @staticmethod
    def _hits_midband(box_xyxy: tuple, mid_x: float, half_band: float) -> bool:
        """中间带命中判断（代替原“中线命中”）"""
        x1, _, x2, _ = map(float, box_xyxy)
        xmin, xmax = min(x1, x2), max(x1, x2)
        band_l, band_r = mid_x - half_band, mid_x + half_band
        return not (xmax < band_l or xmin > band_r)

    def save_cam_cloud_with_yolo(
            self,
            img: np.ndarray,
            points_cam_all: np.ndarray,
            boxes_xyxy: np.ndarray,
            out_path: str,
            *,
            # filter_by_midline: bool = True,  # 原参数保留为注释，新增 filter_mode 以支持“中心线/中间带”两种可视化过滤
            filter_mode: str = "midband",       # 新增：'midband' | 'midline' | 'none'
            point_size: int = 2,
    ):
        """
        在“去畸变后的图像(img_ud)”上，叠加相机系点云投影 + YOLO框，并保存。
        参数:
          - img: 原始图（未去畸变）
          - points_cam_all: 相机系点(已在相机系，且已用 self.proj.project_points 过滤出 Z>0 且在图内的点)
          - boxes_xyxy: (N,4) 的像素框，基于去畸变图 img_ud 的坐标系
          - out_path: 保存路径
          - filter_by_midline: 是否按图像水平中线的 x 过滤（与主流程一致）
        """
        # 1) 先得到与 YOLO 一致的去畸变图（你的 YOLO 就是用 img_ud 预测的）
        img_ud = self.proj.undistort_image(img)
        vis = img_ud.copy()
        H, W = vis.shape[:2]

        # 2) 把“相机系点”投影到像素 (注意: points_cam_all 已经是相机系 + 已经筛过 valid 的)
        #    这里仅做深度着色并画点
        if points_cam_all.size > 0:
            z_vals = points_cam_all[:, 2]
            z_min, z_max = np.percentile(z_vals, 5), np.percentile(z_vals, 95)
            z_norm = np.clip((z_vals - z_min) / (z_max - z_min + 1e-6), 0, 1)
            cmap = plt.cm.jet(z_norm)[:, :3]  # RGB in [0,1]
            colors = (cmap[:, ::-1] * 255).astype(np.uint8)  # 转 BGR

            # 用内参 new_K 把相机系点反投回像素
            proj, _ = cv2.projectPoints(
                points_cam_all.astype(np.float32), np.zeros(3), np.zeros(3), self.proj.new_K, np.zeros(5)
            )
            uv = proj.reshape(-1, 2).astype(int)

            # 画点
            for (u, v), color in zip(uv, colors):
                if 0 <= u < W and 0 <= v < H:
                    cv2.circle(vis, (u, v), point_size, color.tolist(), -1)

        # 3) 叠加 YOLO 框（可选择“中间带”或“中心线”过滤逻辑，与你主流程一致）
        mid_x = W * 0.5
        half_band_draw = (self.MID_BAND_W_PIX * 0.5 if self.MID_BAND_W_PIX is not None
                          else max(6.0, W * self.MID_BAND_W_RATIO * 0.5))
        
        # --- 原新增逻辑已移除，改为由主流程根据空输出状态决定是否打印 ---
        # ----------------------------------

        if str(filter_mode).lower() == "midband":
            # 新增：绘制红色中间带矩形
            band_l = int(max(0.0, mid_x - half_band_draw))
            band_r = int(min(float(W - 1), mid_x + half_band_draw))
            cv2.rectangle(vis, (band_l, 0), (band_r, H - 1), (0, 0, 255), 2)
        elif str(filter_mode).lower() == "midline":
            # 新增：绘制红色中心线
            cx_i = int(round(mid_x))
            cv2.line(vis, (cx_i, 0), (cx_i, H - 1), (0, 0, 255), 2)

        for box in boxes_xyxy:
            x1, y1, x2, y2 = map(float, box)
            # if filter_by_midline:
            #     if not self._hits_midband([x1, y1, x2, y2], mid_x, half_band_draw):
            #         continue
            mode = str(filter_mode).lower()
            if mode == "midband":
                if not self._hits_midband([x1, y1, x2, y2], mid_x, half_band_draw):
                    continue
            elif mode == "midline":
                if not self.midline_hits_box_xrange([x1, y1, x2, y2], mid_x):
                    continue
            else:
                pass  # 'none'：不做过滤
            # 画框（绿色）
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

        cv2.imwrite(str(out_path), vis)
        # 保存成功，不打印（由调用方决定是否记录）

    def _cc_candidates_world_y(
        self,
        pts_cam_all: np.ndarray,
        trolley_pos_plc: float,
        *,
        slot_size: str = "40f",
        cam_height: float = None,
        x_center_cam: float = -3.0,
        clip_percentile: float = 1.0,
        dy: float = 0.01,
        dz: float = 0.01,
        morph_y_pix: int = 17,
        morph_z_pix: int = 3,
        min_component_area: int = 900,
        width_min_m: float = 2.4,
        width_max_m: float = 2.5,
        flip_z_up: bool = True,
        world_bias: float = 0.0,
        # ★ 新增：特殊 5/6 层宽度范围
        special_width_min_m: float = 2.0,
        special_width_max_m: float = 2.4,

        #小车方向合法范围
        y_valid_min_m: float = 0.0,
        y_valid_max_m: float = 19.0,
        do_log: bool = False
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """
        简化版逻辑：

        1. X 方向裁剪（只保留当前槽位前后的点）；
        2. 在 (Y, Z') 平面上做一次连通域，按高度中心筛选出合格高度带；
        3. 用这些高度带过滤点，再做一次连通域；
        4. 对每个连通域：
            - 计算 Y 向跨度 y_span；
            - 若 width_min_m <= y_span <= width_max_m → 记入 normal_cands；
            - 若 special_width_min_m <= y_span < width_min_m 且层数为 5/6 → 记入 special_cands。
        5. 返回 (normal_cands, special_cands)，每个元素为 (Yw, h_center)。
        """

        if pts_cam_all is None or pts_cam_all.size == 0:
            return [], []

        # 常量
        H_MIN_KEEP = 1.0  # m，高度下限
        H_MAX_KEEP = 18.0  # m，高度上限
        WORLD_BIAS = world_bias  # Yw 偏置
        HEIGHT_BAND_DELTA = 0.1  # m：±0.1m 高度带

        # 1) 用尺寸得到 X 向带宽
        tag, L_m = self._normalize_slot_size(slot_size)  # 20f/40f/45f → 6.06/12.19/13.72
        half_w = 0.5 * L_m  # 槽位半长（用于 X 方向裁剪）
        x_min = x_center_cam - half_w  # X 裁剪下界
        x_max = x_center_cam + half_w  # X 裁剪上界

        Xc = pts_cam_all[:, 0]
        keep_x = (Xc >= x_min) & (Xc <= x_max)
        # 原代码
        # pts_cut = pts_cam_all[keep_x]
        # 新增代码：过滤掉可能存在的 NaN 或 Inf 值，防止后续计算崩溃
        pts_tmp = pts_cam_all[keep_x]
        keep_valid = np.all(np.isfinite(pts_tmp), axis=1)
        pts_cut = pts_tmp[keep_valid]

        if pts_cut.size == 0:
            return [], []

        # 2) 构造 Y 与 Z'（高度量）
        if cam_height is None:
            cam_height = float(self.CAM_HEIGHT)
        Y_all = pts_cut[:, 1].astype(np.float64)
        Zp_all = float(cam_height) - pts_cut[:, 2].astype(np.float64)

        # 3) 鲁棒范围
        p = float(clip_percentile)
        if p > 0:
            y_min_all, y_max_all = np.percentile(Y_all, [p, 100 - p])
            z_min_all, z_max_all = np.percentile(Zp_all, [p, 100 - p])
        else:
            y_min_all, y_max_all = float(np.min(Y_all)), float(np.max(Y_all))
            z_min_all, z_max_all = float(np.min(Zp_all)), float(np.max(Zp_all))
        if y_max_all <= y_min_all:
            y_min_all, y_max_all = float(np.min(Y_all)), float(np.max(Y_all))
        if z_max_all <= z_min_all:
            z_min_all, z_max_all = float(np.min(Zp_all)), float(np.max(Zp_all))

        # 4) 画布尺寸
        # 原代码
        # img_w = max(2000, int(np.ceil((y_max_all - y_min_all) / float(dy))))
        # img_h = max(1400, int(np.ceil((z_max_all - z_min_all) / float(dz))))
        # 新增代码：确保分母不为零
        diff_y = max(1e-5, y_max_all - y_min_all)
        diff_z = max(1e-5, z_max_all - z_min_all)
        img_w = max(2000, int(np.ceil(diff_y / float(dy))))
        img_h = max(1400, int(np.ceil(diff_z / float(dz))))

        def to_u(y):
            # 原代码
            # return int(np.clip((y - y_min_all) / (y_max_all - y_min_all) * (img_w - 1), 0, img_w - 1))
            # 新增代码
            return int(np.clip((y - y_min_all) / diff_y * (img_w - 1), 0, img_w - 1))

        def to_v(zp):
            # 原代码
            # v = (zp - z_min_all) / (z_max_all - z_min_all) * (img_h - 1)
            # 新增代码
            v = (zp - z_min_all) / diff_z * (img_h - 1)
            if flip_z_up:
                v = (img_h - 1) - v
            return int(np.clip(v, 0, img_h - 1))

        def v_to_zp(v):
            v_eff = (img_h - 1 - v) if flip_z_up else v
            # 原代码
            # return z_min_all + (v_eff / (img_h - 1)) * (z_max_all - z_min_all)
            # 新增代码
            return z_min_all + (v_eff / (img_h - 1)) * diff_z

        def build_occ_from_points(Y_vals: np.ndarray, Zp_vals: np.ndarray) -> np.ndarray:
            """将点(y,z')映射到占据图。"""
            occ = np.zeros((img_h, img_w), np.uint8)
            N = Y_vals.shape[0]
            step = 1
            if N > 2_000_000:
                step = int(np.ceil(N / 2_000_000.0))
            for i in range(0, N, step):
                occ[to_v(Zp_vals[i]), to_u(Y_vals[i])] = 255
            return occ

        def morph_and_cc(occ: np.ndarray):
            """形态学 + 连通域"""
            k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, morph_y_pix), max(1, morph_z_pix)))
            occ_close = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, k_close, iterations=1)
            occ_clean = cv2.morphologyEx(
                occ_close, cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                iterations=1
            )
            num, labels, stats, cents = cv2.connectedComponentsWithStats(occ_clean, connectivity=8)
            return num, labels, stats, cents

        # =========================
	        # 阶段 1：高度合格的连通域 -> 生成高度带
        # =========================
        occ1 = build_occ_from_points(Y_all, Zp_all)
        num1, labels1, stats1, _ = morph_and_cc(occ1)
        if num1 <= 1:
            return [], []

        height_bands = []  # [(low, high), ...] 使用 comp_h_center±0.1m
        for cid in range(1, num1):
            x, y, w, h, area = stats1[cid]
            if int(area) < int(min_component_area):
                continue
            mask = (labels1 == cid)
            vs, us = np.where(mask)
            if us.size < 50:
                continue

            zp_vals = v_to_zp(vs)
            zp_lo = float(np.min(zp_vals))
            zp_hi = float(np.max(zp_vals))
            comp_h_center = float(0.5 * (zp_hi + zp_lo))

            # 高度过滤
            if comp_h_center < H_MIN_KEEP or comp_h_center > H_MAX_KEEP:
                continue

            # 生成高度带 [center-0.1, center+0.1]
            band_lo = comp_h_center - HEIGHT_BAND_DELTA
            band_hi = comp_h_center + HEIGHT_BAND_DELTA
            height_bands.append((band_lo, band_hi))
        if not height_bands:
            return [], []

        # =========================
	        # 阶段 2：用高度带过滤点 -> 重新连通域 -> 宽度筛选 + 5/6 层特殊逻辑
        # =========================
        Zp = Zp_all
        keep_h = np.zeros_like(Zp, dtype=bool)
        for (blo, bhi) in height_bands:
            keep_h |= ((Zp >= blo) & (Zp <= bhi))

        if not np.any(keep_h):
            return [], []

        Y2 = Y_all[keep_h]
        Zp2 = Zp_all[keep_h]
        occ2 = build_occ_from_points(Y2, Zp2)
        num2, labels2, stats2, _ = morph_and_cc(occ2)
        if num2 <= 1:
            return [], []

        normal_cands: list[tuple[float, float]] = []
        special_cands: list[tuple[float, float]] = []

        for cid in range(1, num2):
            x, y, w, h, area = stats2[cid]
            if int(area) < int(min_component_area):
                continue
            mask = (labels2 == cid)
            vs, us = np.where(mask)
            if us.size < 50:
                continue

            # —— 高度中心（检查一次，防止奇怪分裂）
            zp_vals = v_to_zp(vs)
            zp_lo = float(np.min(zp_vals))
            zp_hi = float(np.max(zp_vals))
            comp_h_center = float(0.5 * (zp_hi + zp_lo))
            if comp_h_center < H_MIN_KEEP or comp_h_center > H_MAX_KEEP:
                continue

            # 先减掉 H_Side 得到真实高度，用来算层数
            h_center = comp_h_center - self.H_Side
            tiers_est = self.tiers_from_hcenter(h_center)

            # —— Y 向宽度
            y_vals = y_min_all + (us.astype(np.float64) / (img_w - 1)) * (y_max_all - y_min_all)
            y_lo = float(np.min(y_vals))
            y_hi = float(np.max(y_vals))
            y_span = y_hi - y_lo
            # 使用条件日志
            # _conditional_log(f"[cc_candidates] cid={cid} y_span={y_span:.3f}", do_log)
            _conditional_log(f"[连通域候选] cid={cid} y_span={y_span:.3f}", do_log)  # 英文日志替换为中文

            # 直接取中心
            y_c = 0.5 * (y_lo + y_hi)
            Yw = float(trolley_pos_plc) - float(y_c) + float(self.TROLLEY_OFFSET) + WORLD_BIAS

            if not np.isfinite(Yw):
                continue

            # 强制限制输出范围 0~19m
            if Yw < float(y_valid_min_m) or Yw > float(y_valid_max_m):
                continue
            
            # ===== 宽度 + 层数判定 =====
	            # 1) 正常宽度：2.4~2.5 → normal_cands（不限层数）
            if float(width_min_m) <= y_span <= float(width_max_m):
                normal_cands.append((Yw, h_center))
                continue

	            # 2) 特殊宽度：2.0~2.4 且 5/6 层 → special_cands
            if (float(special_width_min_m) <= y_span < float(width_min_m)
                    and tiers_est in (5, 6)):
                special_cands.append((Yw, h_center))
                continue

            # 其他宽度直接丢弃（不记录，避免刷屏）

        # _conditional_log(f"normal_cands: {normal_cands}", do_log)
        _conditional_log(f"常规候选: {normal_cands}", do_log)  # 英文日志替换为中文
        # _conditional_log(f"special_cands: {special_cands}", do_log)
        _conditional_log(f"特殊候选: {special_cands}", do_log)  # 英文日志替换为中文
        return normal_cands, special_cands

    def _replace_trolley_from_candidates(self, base_trolley: float, cc_cands_Yw: list[tuple[float, float]],
                                         vis_height: float,
                                         *,
                                         max_gap_m: float = 1.5,
                                         max_h_gap_m: float = 1.0,
                                         do_log: bool = False,
                                         ):
        """
        简化版逻辑：
          - base_trolley 只用于在候选点云中心中选最近的一个；
          - 返回最近的点云中心；
	          - 若所有候选都离 base_trolley 超过 MAX_GAP_M，则返回 None（不输出）。
        """

	        # 1) 基本校验：base_trolley 必须是有限数
        try:
            b = float(base_trolley)
            if not np.isfinite(b):
                return None
        except Exception:
            return None

        # 候选列表为空 → 直接不输出
        if not cc_cands_Yw:
            _conditional_log(
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [cc_choose] "
                f"base_trolley={float(base_trolley):.3f} vh={float(vis_height):.3f} "
                f"cands=0 -> None",
                do_log
            )
            return None

        # 2) vis_height 必须是有限数
        try:
            vh = float(vis_height)
            if not np.isfinite(vh):
                return None
        except Exception:
            return None

        near = []
        for item in cc_cands_Yw:
            try:
                # 兼容一下：如果某次传进来是单值，也别崩
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    yw, h_center = item[0], item[1]
                else:
                    continue

                yw = float(yw)
                h_center = float(h_center)

                if (np.isfinite(yw) and np.isfinite(h_center)
                        and abs(yw - b) <= float(max_gap_m)
                        and abs(h_center - vh) <= float(max_h_gap_m)):
                    near.append((yw, h_center))
            except Exception:
                pass

        # 没有任何候选落在近邻范围内 → 不输出
        if not near:
            _conditional_log(
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [cc_choose] "
                f"base_trolley={float(b):.3f} vis_h={float(vh):.3f} "
                f"cands={len(cc_cands_Yw)} near=0 "
                f"(max_gap={float(max_gap_m):.2f}, max_h_gap={float(max_h_gap_m):.2f}) -> None",
                do_log
            )
            return None

        # 3) 在近邻候选中，选离图像中心 home 所在的 Yw 位置最近的一个作为最终输出
        best_cand, best_h = min(near, key=lambda t: abs(t[0] - b))
        _conditional_log(
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [cc_choose] "
            f"base_trolley={float(b):.3f} vis_h={float(vh):.3f} "
            f"cands={len(cc_cands_Yw)} near={len(near)} "
            f"choose_yw={float(best_cand):.3f} choose_h={float(best_h):.3f} "
            f"(max_gap={float(max_gap_m):.2f}, max_h_gap={float(max_h_gap_m):.2f}) "
            f"near_preview={near[:3] if len(near) > 3 else near}",
            do_log
        )
        return float(best_cand)

    def _compute_scene_top_height(
            self,
            pts_cam_all: np.ndarray,
            max_height: float = 17.4,
            do_log: bool = False,
    ) -> float:
        """
        简化逻辑：
	        1. 使用相机系点云 pts_cam_all（必须 Zc > 0）
	        2. 生成 Y–Zp（高度 = CAM_HEIGHT - Zc）平面二维图
        3. OpenCV 连通域 -> 去掉离散小块
        4. 连通域宽度 >= 2 米认为是有效“平面”
	        5. 对每个有效平面取 its 高度中心（zp_hi+zp_lo)/2
        6. 最高的中心高度作为 scene top height
        7. 超过 max_height 的忽略
        """

        if pts_cam_all is None or pts_cam_all.size == 0:
            return 0.0

        pts = np.asarray(pts_cam_all, dtype=np.float32)
        if pts.shape[1] < 3:
            return 0.0

        Xc = pts[:, 0]
        Yc = pts[:, 1]
        Zc = pts[:, 2]

        # 只取 Z > 0 且有限
        mask = np.isfinite(Zc) & (Zc > 0.0)
        if not np.any(mask):
            return 0.0

        Y = Yc[mask].astype(np.float64)
        Zp = float(self.CAM_HEIGHT) - Zc[mask].astype(np.float64)

        # 过滤超过 max_height 的
        valid = Zp <= float(max_height)
        if not np.any(valid):
            return 0.0

        Y = Y[valid]
        Zp = Zp[valid]

        # ---- 生成 Y–Zp 2D 平面 ----
        # 分辨率
        dy = 0.01
        dz = 0.01

        y_min, y_max = float(np.min(Y)), float(np.max(Y))
        z_min, z_max = float(np.min(Zp)), float(np.max(Zp))

        img_w = int(np.ceil((y_max - y_min) / dy)) + 1
        img_h = int(np.ceil((z_max - z_min) / dz)) + 1

        if img_w < 50 or img_h < 50:
            return 0.0

        def to_u(y):
            return int(np.clip((y - y_min) / dy, 0, img_w - 1))

        def to_v(zp):
            return int(np.clip((zp - z_min) / dz, 0, img_h - 1))

        occ = np.zeros((img_h, img_w), np.uint8)
        for i in range(Y.shape[0]):
            occ[to_v(Zp[i]), to_u(Y[i])] = 255

        # ---- 连通域分析 ----
        num, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
        if num <= 1:
            return 0.0

        height_centers = []

        for cid in range(1, num):
            x, y, w, h, area = stats[cid]

            # ① 连通域太小 => 噪声
            if area < 500:
                continue

            mask = (labels == cid)
            vs, us = np.where(mask)
            if vs.size < 50:
                continue

            # ② 转回高度 Zp
            zp_vals = z_min + vs.astype(np.float64) * dz
            zp_lo = float(np.min(zp_vals))
            zp_hi = float(np.max(zp_vals))
            comp_h_center = 0.5 * (zp_lo + zp_hi)

	            # ③ 宽度要求：Y 范围至少 2 米 => 地面/顶面“平面”
            y_vals = y_min + us.astype(np.float64) * dy
            width_m = float(np.max(y_vals) - np.min(y_vals))
            if width_m < 2.0:  # ★ 你要求的条件
                continue

            # ④ 保存高度中心
            height_centers.append(comp_h_center)

        if not height_centers:
            return 0.0

        h = float(np.max(height_centers))
        h = max(0.0, min(h, float(max_height - self.H_Side)))
        # _conditional_log(f"[compute_scene_top] 最高: {h}", do_log)
        _conditional_log(f"[计算场景顶部] 最高: {h}", do_log)  # 英文日志替换为中文
        return h

    def compute_row_side_heights(
            self,
            points_cam_all: np.ndarray,
            trolley_pose: float,
            rid: int,
            *,
            slot_size: str = "40f",
            row_center_offset: float = 0.0,
            lane_width_m: float = 2.6,
            x_center_world: float = 0.0,
            h_side: float = 0.0,
    ) -> tuple[Optional[float], Optional[float]]:
        """
	        为单个 row（rid：1..6）计算左右外侧高度。
        使用与 check_empty_row 相同的“世界系外侧条带”逻辑，
        但只关心左右高度，不做空排判断。

        返回: (left_height, right_height)，若某侧点数不足则为 None。
        """
        if points_cam_all is None or points_cam_all.size == 0:
            return None, None

        # 1) Camera → World/大车系（与 check_empty_row 一致）
        Xc = points_cam_all[:, 0]
        Yc = points_cam_all[:, 1]
        Zc = points_cam_all[:, 2]

        Xw = -Xc
        Yw = float(trolley_pose) - Yc + float(self.TROLLEY_OFFSET)

        # 2) 参数与 check_empty_row 保持一致
        slot_size = str(slot_size).lower()
        L_m = float(self.SLOT_LENGTHS_M.get(slot_size, 12.19))
        half_L = L_m * 0.5

        half_w = float(lane_width_m) * 0.5
        gap = float(self.OFFSET_M)  # 空带
        outward = float(self.HALF_W_M)  # 外侧条带宽度
        min_flank = int(self.MIN_FLANK)

        # 注意：这里沿用你在 check_empty_row 中写死的行中心数组 + 偏移
        row_centers_world = self.ROW_POSITION_REFERENCE + float(row_center_offset)

        # rid 是 1..6，对应 row_centers_world[1..6]
        if rid < 1 or rid > 6:
            return None, None
        yc_world = float(row_centers_world[rid])

        # 槽中心 X 范围
        X_left_edge_world = float(x_center_world - half_L)
        X_right_edge_world = float(x_center_world + half_L)

        # ========== 左侧条带 ==========
        left_band_min_xw = X_left_edge_world - (gap + outward)
        left_band_max_xw = X_left_edge_world - gap
        left_mask = (
                (Xw >= left_band_min_xw) & (Xw <= left_band_max_xw) &
                (Yw >= (yc_world - half_w)) & (Yw <= (yc_world + half_w))
        )
        Zc_left = Zc[left_mask]
        if Zc_left.size > 0:
            Zc_left = Zc_left[np.isfinite(Zc_left)]

        h_left: Optional[float] = None
        if Zc_left.size >= min_flank:
            zL = self.robust_median(Zc_left)
            if np.isfinite(zL):
                h_left = self.CAM_HEIGHT - zL - h_side
                h_left = max(0.0, float(h_left))

        # ========== 右侧条带 ==========
        right_band_min_xw = X_right_edge_world + gap
        right_band_max_xw = X_right_edge_world + gap + outward
        right_mask = (
                (Xw >= right_band_min_xw) & (Xw <= right_band_max_xw) &
                (Yw >= (yc_world - half_w)) & (Yw <= (yc_world + half_w))
        )
        Zc_right = Zc[right_mask]
        if Zc_right.size > 0:
            Zc_right = Zc_right[np.isfinite(Zc_right)]

        h_right: Optional[float] = None
        if Zc_right.size >= min_flank:
            zR = self.robust_median(Zc_right)
            if np.isfinite(zR):
                h_right = self.CAM_HEIGHT - zR - h_side
                h_right = max(0.0, float(h_right))

        return h_left, h_right

    def compute_all_rows_side_heights(
            self,
            points_cam_all: np.ndarray,
            trolley_pose: float,
            *,
            slot_size: str = "40f",
            row_center_offset: float = 0.0,
            lane_width_m: float = 2.6,
            x_center_world: float = 0.0,
            h_side: float = 0.0,
    ) -> dict[int, tuple[Optional[float], Optional[float]]]:
        """
        每帧只算一次：返回 {1:(L1,R1), 2:(L2,R2), ..., 6:(L6,R6)}
        没有则为 (None,None)
        """
        out: dict[int, tuple[Optional[float], Optional[float]]] = {}
        for rid in range(1, 7):
            out[rid] = self.compute_row_side_heights(
                points_cam_all=points_cam_all,
                trolley_pose=trolley_pose,
                rid=rid,
                slot_size=slot_size,
                row_center_offset=row_center_offset,
                lane_width_m=lane_width_m,
                x_center_world=x_center_world,
                h_side=h_side,
            )
        return out

    def _aggregate_dual20_per_row(self, dual20_items: list[dict]) -> list[dict]:
        """
	        双20最终聚合逻辑（按你的要求）：
	        - 输入 dual20_items 来自 self._dual20_buf，每个元素已经包含：
          row_index, side_label, container_pos=(gantry,trolley,height),
          tiers.total_tiers, left_height, right_height
        - 先按 row_index 分组；
        - 每一排只保留“高度最高”的 20 尺箱子（不用再区分左右）；
        - 输出时：
            size 统一为 "D20f"
            container_pos / tiers 取该排最高的那个
            left_height / right_height 直接用这个候选里的值
        """

        # 1) 按 row_index 分组
        rows: dict[int, list[dict]] = {}
        for it in dual20_items:
            rid = int(it.get("row_index", -1))
            if rid <= 0:
                # 无效行号直接跳过
                continue
            rows.setdefault(rid, []).append(it)

        outs: list[dict] = []

        for rid, lst in rows.items():
            if not lst:
                continue

	            # 2) 选“高度最高”的那个（container_pos[2] 即 h_center）
            best = max(
                lst,
                key=lambda d: float(d["container_pos"][2])
            )

	            # 3) 取出左右高度（如果某侧没有就保持 None）
            left_h = best.get("left_height", None)
            right_h = best.get("right_height", None)

            # 4) 组装最终输出，size 统一为 D20f
            outs.append({
                "row_index": int(rid),
                "size": "D20f",  # 按你说的：标签统一为 D20f，不再区分左右
                "container_pos": best["container_pos"],
                "tiers": {"total_tiers": int(best["tiers"]["total_tiers"])},
                "left_height": (None if left_h is None else float(left_h)),
                "right_height": (None if right_h is None else float(right_h)),
            })

        return outs

    def _decide_side_mode_for_high_tier(self, is_complete, kxy, kcf, box_ud):
        """
        根据已有角点信息，判断 5/6 层应该用哪一侧做锚点补齐：

          返回:
            "left"  -> 左侧两个角点可靠 → 左侧补齐右侧
            "right" -> 右侧两个角点可靠 → 右侧补齐左侧
            None    -> 无法明确哪一侧 → 本框不允许补齐（直接丢弃）

        参数：
          is_complete : bool，由 self._is_box_complete(kxy, kcf) 给出（你原来的函数）
	          kxy         : (N, 2) 的角点坐标（UD 域）
          kcf         : (N,) 或 (N,1) 的角点置信度
          box_ud      : [x1u, y1u, x2u, y2u]，UD 框
        """
        if not isinstance(kxy, np.ndarray) or kxy.shape[0] < 2 or (kcf is None):
            return None  # 没什么角点信息，直接放弃补齐
        elif is_complete:
            return None
        x1u, _, x2u, _ = map(float, box_ud)
        cx_box_ud = 0.5 * (x1u + x2u)

        # 角点置信度阈值，可按你模型情况调
        KP_CONF_TH = 0.5

        left_cnt = 0
        right_cnt = 0

        # 只看前 4 个角点（和 is_complete 用的那 4 个一致）
        n_use = min(4, kxy.shape[0])
        for j in range(n_use):
            conf_j = None
            if isinstance(kcf, (list, tuple, np.ndarray)):
                try:
                    conf_j = float(kcf[j])
                except Exception:
                    conf_j = None

            if conf_j is None or conf_j < KP_CONF_TH:
                continue

            xj = float(kxy[j, 0])
            if xj < cx_box_ud:
                left_cnt += 1
            else:
                right_cnt += 1

        # 明确只有一侧有两个角点的情况才认定：
        if left_cnt >= 2 and right_cnt < 2:
            return "left"
        if right_cnt >= 2 and left_cnt < 2:
            return "right"

        # 其余情况（两边都有或者都不够） → 不做补齐
        return None

    def process_frame(self, inputs: dict, do_log: bool = False):
        """
            keys:
                img: ndarray
                plc: dict[str, str]
                slot_size: int
                lidar_groups: list[dict]
        """

        img = inputs["img"]
        plc = inputs.get("plc", None)
        trolley_pos = plc.get("trolley_pos") if isinstance(plc, dict) else None
        raw_slot = inputs.get("slot_size", 40)
        slot_size, L_m = self._normalize_slot_size(raw_slot)
        if "lidar_groups" in inputs and isinstance(inputs["lidar_groups"], (list, tuple)):
            cam_chunks = []
            for g in inputs["lidar_groups"]:
                pts_g = g.get("points", None)
                T_g = g.get("T", None)
                if pts_g is None or T_g is None:
                    continue
                if isinstance(pts_g, np.ndarray) and pts_g.size == 0:
                    continue

                # 先用本组外参把点从 LiDAR_g → Camera
                pts_cam_g = self.proj._transform_points(pts_g, T_g)

	                # （可选）本组相机Z轴微调：dz_cam_z
                dz = g.get("dz_cam_z", 0.0)
                if dz is not None:
                    try:
                        dz = float(dz)
                        if dz != 0.0 and pts_cam_g.size > 0:
                            pts_cam_g[:, 2] += dz
                    except Exception:
                        pass

                cam_chunks.append(pts_cam_g)
            if len(cam_chunks) == 0:
                return []

            # 拼接后，再统一投影得到 uv + valid；最后只保留 valid 的点
            pts_cam_all = np.vstack(cam_chunks).astype(np.float32)
            _, uv_all, valid = self._project_points_from_cam(pts_cam_all)
            #根据图像尺寸进行裁剪
            # pts_cam_all = pts_cam_all[valid]
            # uv_all = uv_all[valid]

        scene_top_h = self._compute_scene_top_height(
            pts_cam_all=pts_cam_all,
            max_height=17.4,
            do_log=do_log,
        )
        if pts_cam_all.shape[0] == 0:
            return []
        img_ud = self.proj.undistort_image(img)
        # cv2.imwrite(
        #     "/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/data_save/undistort_test.jpg",
        #     img_ud)
        H, W = img_ud.shape[:2]
        mid_x = W * 0.5
        u_all, v_all = uv_all[:, 0], uv_all[:, 1]

        r = self._yolo.predict(
            source=img_ud, imgsz=self.IMGSZ, conf=self.CONF, device=self.DEVICE, verbose=False, save=False
        )[0]
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        kpts_xy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else np.zeros((0, 0, 2))
        kpts_conf_all = (
            r.keypoints.conf.cpu().numpy() if (r.keypoints is not None and r.keypoints.conf is not None) else None
        )

        fx, fy = float(self.proj.new_K[0, 0]), float(self.proj.new_K[1, 1])
        cx, cy = float(self.proj.new_K[0, 2]), float(self.proj.new_K[1, 2])

        results = []
        try:
            if do_log and self.debug_picture:
                out_vis = f"/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/data_save/test_cam_{self.cam_id}.jpg"
                self.save_cam_cloud_with_yolo(
                    img=img,
                    points_cam_all=pts_cam_all,
                    boxes_xyxy=boxes,
                    out_path=out_vis,
                    filter_mode=("midline" if str(slot_size).strip().lower() in ("20", "20f") else "midband"),
                )
                # _conditional_log(f"[debug] 相机系点云 + YOLO框 已保存: {out_vis}", do_log)
                _conditional_log(f"[调试] 相机系点云 + YOLO框 已保存: {out_vis}", do_log)  # 英文日志替换为中文
        except Exception as _e:
            # _conditional_log(f"[warn] save_cam_cloud_with_yolo failed: {_e}", do_log)
            _conditional_log(f"[警告] 保存带有YOLO的相机点云失败: {_e}", do_log)  # 英文日志替换为中文

        # —— 在单框循环之前，准备全局连通域候选（只做一次）——
        cc_cands_Yw, cc_cands_Yw_special = self._cc_candidates_world_y(
            pts_cam_all=pts_cam_all,
            trolley_pos_plc=trolley_pos,
            slot_size=slot_size,  # ← 使用本帧输入尺寸决定带宽(米)
            x_center_cam=self.X_Center_World,
            world_bias=self.World_Bias,
            do_log=do_log
        )

        half_band = (self.MID_BAND_W_PIX * 0.5 if self.MID_BAND_W_PIX is not None
                     else max(6.0, W * self.MID_BAND_W_RATIO * 0.5))  # 像素半宽

        # —— 每帧只计算一次 1..6 排的左右侧高度 ——（统一来源）
        row_side_map = self.compute_all_rows_side_heights(
            points_cam_all=pts_cam_all,
	            trolley_pose=trolley_pos,  # 注意：这里用 plc 的 trolley_pos（你后面空排也是用它）
            slot_size=slot_size,
            row_center_offset=self.row_center_offset,
            lane_width_m=self.LANE_WIDTH_M,
            x_center_world=self.X_Center_World,
            h_side=self.H_Side,
        )

        for i in range(len(boxes)):
	            # 1) 过滤（UD）：根据 slot_size 选择过滤策略
            use_size = str(slot_size).strip().lower()
            hit_ok = True
            if use_size in ("20", "20f"):
                # 新增：20尺使用“中心线命中”过滤
                hit_ok = self.midline_hits_box_xrange(boxes[i], mid_x)
            else:
                # 新增：40/45 尺使用“中间带命中”过滤
                hit_ok = self._hits_midband(boxes[i], mid_x, half_band)
            if not hit_ok:
                if do_log:
                    # print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [filter] box={i} skipped "
                    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [过滤] box={i} skipped "  # 英文日志替换为中文
                          f"slot={slot_size} mid_x={mid_x:.1f} half_band={half_band:.1f}")
                continue
            x1, y1, x2, y2 = map(float, boxes[i])

            in_mask = (u_all >= x1) & (u_all <= x2) & (v_all >= y1) & (v_all <= y2)
            in_pts = pts_cam_all[in_mask]
            if in_pts.shape[0] < self.MIN_IN:
                _conditional_log(
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [skip_min_points] box={i} "
                    f"N={in_pts.shape[0]} < MIN_IN={self.MIN_IN}",
                    do_log
                )
                continue

            z_med = float(np.median(in_pts[:, 2]))
            if not np.isfinite(z_med) or z_med <= 0:
                _conditional_log(
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [skip_invalid_z] box={i} z_med={z_med}",
                    do_log
                )
                continue
            z_plane = max(1e-3, z_med)

            X_left_edge = (x1 - cx) * z_plane / fx
            X_right_edge = (x2 - cx) * z_plane / fx
            if X_left_edge > X_right_edge:
                X_left_edge, X_right_edge = X_right_edge, X_left_edge
            Y_top = (y1 - cy) * z_plane / fy
            Y_bottom = (y2 - cy) * z_plane / fy
            if Y_top > Y_bottom:
                Y_top, Y_bottom = Y_bottom, Y_top

            # 用原框中心估层
            u_c0, v_c0 = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            pos_x0, pos_y0, pos_z0 = self.proj.pixel_to_camera(u_c0, v_c0, z_med)
            _, _, h_center0 = self._convert_pos((pos_x0, pos_y0, pos_z0), trolley_pos, T_matrix=self.Extra_Change,
                                                Gantry_Pos=self.Gantry_Pos, do_log=do_log)
            tiers_est = self.tiers_from_hcenter(h_center0)

            # === 完整性优先 ===
            kxy = kpts_xy[i] if len(kpts_xy) > i else []
            kcf = kpts_conf_all[i] if (kpts_conf_all is not None and len(kpts_conf_all) > i) else None
            is_complete = self._is_box_complete(kxy, kcf)
            size_pred, _, _, _ = self.classify_20_40_45_by_ratio([x1, y1, x2, y2])
            skip_high_tier_refine = (size_pred == "20f")
            used_strong_size = None
            X_left_for_heights, X_right_for_heights = X_left_edge, X_right_edge
            pos_cam_x, pos_cam_y, pos_cam_z = pos_x0, pos_y0, pos_z0

            # 基于现有角点信息，判断是左侧/右侧/对称补齐
            side_mode = self._decide_side_mode_for_high_tier(
                is_complete=is_complete,
                kxy=kxy,
                kcf=kcf,
                box_ud=[x1, y1, x2, y2],
            )

            if tiers_est in (5, 6):
                if is_complete or skip_high_tier_refine:
                    continue
                # 严格要求：必须能明确是左侧或右侧，才允许补齐
                if side_mode not in ("left", "right"):
                    _conditional_log(
                        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [skip_high_tier_refine] box={i} "
                        f"tiers={tiers_est} side_mode={side_mode}",
                        do_log
                    )
                    continue
                # 槽长(米)→像素长度（仿射旋转不改尺度）
                delta_u_pix = (fx * float(L_m)) / float(z_plane)

                # 按 side_mode 选择锚点：
                if side_mode == "left":
                    # 左侧两个角点：左边锚点 + 槽长 → 补齐右侧
                    x_left_rot = float(min(x1, x2))
                    x_right_rot = x_left_rot + delta_u_pix
                elif side_mode == "right":
                    # 右侧两个角点：右边锚点 - 槽长 → 补齐左侧
                    x_right_rot = float(max(x1, x2))
                    x_left_rot = x_right_rot - delta_u_pix

                # 防止越界，裁剪到图像宽度
                x_left_rot = max(0.0, x_left_rot)
                x_right_rot = min(float(W), x_right_rot)
                # 新中心（旋转域）→ 逆回 UD
                cx_rot_new = 0.5 * (x_left_rot + x_right_rot)
                cy_rot_new = 0.5 * (min(y1, y2) + max(y1, y2))
	                # 用新中心 ± 槽长/2（像素） 在 UD 求左右边界再反投 X
                u_left = cx_rot_new - 0.5 * delta_u_pix
                u_right = cx_rot_new + 0.5 * delta_u_pix
                X_left_for_heights = (u_left - cx) * z_plane / fx
                X_right_for_heights = (u_right - cx) * z_plane / fx
                # 以新中心重估层，并作为最终中心用于位姿
                pos_cam_x, pos_cam_y, pos_cam_z = self.proj.pixel_to_camera(cx_rot_new, cy_rot_new, z_plane)
                _, _, h_center_new = self._convert_pos((pos_cam_x, pos_cam_y, pos_cam_z), trolley_pos,
                                                       T_matrix=self.Extra_Change, Gantry_Pos=self.Gantry_Pos, do_log=do_log)

                # 补全依据槽长 → 尺寸强指定
                used_strong_size = slot_size
            else:
                # <5 层：不完整直接丢弃
                if not is_complete:
                    _conditional_log(
                        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [skip_incomplete] box={i} tiers={tiers_est}",
                        do_log
                    )
                    continue

                    # 若预期 40f，但当前检测出 20f → 进入“双20”候选缓存
            is_dual20_mode = (slot_size == "40f" and size_pred == "20f")

            if is_dual20_mode:
                # 用最终中心（或原中心）计算位置与高度
                u_c = 0.5 * (x1 + x2)
                v_c = 0.5 * (y1 + y2)
                pos_cam_x, pos_cam_y, pos_cam_z = self.proj.pixel_to_camera(u_c, v_c, z_med)
                gantry_pos, trolley_pos_val, h_center = self._convert_pos(
                    (pos_cam_x, pos_cam_y, pos_cam_z),
                    trolley_pos, T_matrix=self.Extra_Change, Gantry_Pos=self.Gantry_Pos, do_log=do_log
                )
                # if do_log: print(trolley_pos_val)
                cc_new = self._replace_trolley_from_candidates(
                    base_trolley=float(trolley_pos_val),
                    cc_cands_Yw=cc_cands_Yw,
                    vis_height=h_center,
                    do_log=do_log
                )
                if cc_new is None:
                    _conditional_log(
                        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [skip_cc_replace] box={i} dual20 "
                        f"base_trolley={float(trolley_pos_val):.3f} h_center={float(h_center):.3f}",
                        do_log
                    )
                    continue

                # 有更优的点云中心：用它替换视觉中心并输出
                trolley_pos_val = float(cc_new)

                total_tiers = self.tiers_from_hcenter(h_center)
                row_idx = self._get_row_index(trolley_pos_val, do_log=do_log)

                if 1 <= int(row_idx) <= 6:
                    left_h, right_h = row_side_map.get(int(row_idx), (None, None))
                else:
                    left_h, right_h = (None, None)

                # 放入候选，先不进 results，回头统一聚合
                if not hasattr(self, "_dual20_buf"):
                    self._dual20_buf = []
                _conditional_log(
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [dual20_candidate] row={int(row_idx)} "
                    f"h_center={float(h_center):.3f} tiers={int(total_tiers)} "
                    f"left={('None' if left_h is None else float(left_h))} "
                    f"right={('None' if right_h is None else float(right_h))} "
                    f"gantry={float(gantry_pos):.3f} trolley={float(trolley_pos_val):.3f}",
                    do_log
                )
                self._dual20_buf.append({
                    "row_index": int(row_idx),
                    "container_pos": (float(gantry_pos), float(trolley_pos_val), float(h_center)),
                    "tiers": {"total_tiers": int(total_tiers)},
                    "left_height": (None if left_h is None else float(left_h)),
                    "right_height": (None if right_h is None else float(right_h)),
                })
                # 该排检测到20尺 → 刷新TTL，后续若短时间未再看到20尺，也不判空
                try:
                    self._dual20_row_ttl[int(row_idx)] = int(self.DUAL20_TTL_FRAMES)
                except Exception:
                    pass
                continue

            gantry_pos, trolley_pos_val, h_center = self._convert_pos((pos_cam_x, pos_cam_y, pos_cam_z), trolley_pos,
                                                                      T_matrix=self.Extra_Change,
                                                                      Gantry_Pos=self.Gantry_Pos, do_log=do_log)
            # cc_new = self._replace_trolley_from_candidates(base_trolley=float(trolley_pos_val),
            #                                                cc_cands_Yw=cc_cands_Yw, vis_height=h_center, do_log=do_log)  # 原逻辑保留：统一走候选吸附
            # 新增：单20尺模式下，跳过 cc 候选吸附过滤，直接使用 base_trolley 落排
            if str(slot_size).strip().lower() in ("20", "20f"):
                _conditional_log(
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [cc_bypass_20f] box={i} "
                    f"base_trolley={float(trolley_pos_val):.3f} h_center={float(h_center):.3f}",
                    do_log
                )
            else:
                cc_new = self._replace_trolley_from_candidates(
                    base_trolley=float(trolley_pos_val),
                    cc_cands_Yw=cc_cands_Yw,
                    vis_height=h_center,
                    do_log=do_log
                )
                if cc_new is None:
                    _conditional_log(
                        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [skip_cc_replace] box={i} "
                        f"base_trolley={float(trolley_pos_val):.3f} h_center={float(h_center):.3f}",
                        do_log
                    )
                    continue
                trolley_pos_val = float(cc_new)
            total_tiers = self.tiers_from_hcenter(h_center)
            row_idx = self._get_row_index(trolley_pos_val, do_log=do_log)

            # row_idx 是通过 _get_row_index 得到的
            if 1 <= int(row_idx) <= 6:
                h_left, h_right = row_side_map.get(int(row_idx), (None, None))
            else:
                h_left, h_right = (None, None)

            if used_strong_size is not None:
                size_label = used_strong_size
            else:
                size_label, _, _, _ = self.classify_20_40_45_by_ratio([x1, y1, x2, y2])


            # ===== 统一尺寸过滤：除了双 20 特殊分支外，输出尺寸必须和 slot_size 一致 =====
            # slot_size 已在前面通过 _normalize_slot_size 变成 "20f"/"40f"/"45f"
            # 这里只处理正常箱子；双 20 在上面的 is_dual20_mode 分支里已经被 continue 掉了
            if size_label != slot_size:
                _conditional_log(
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [skip_size_mismatch] box={i} "
                    f"detected={size_label} expected={slot_size}",
                    do_log
                )
                continue

            _conditional_log(
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [row_scan] row={int(row_idx)} "
                f"h_center={float(h_center):.3f} tiers={int(total_tiers)} size={size_label} "
                f"left={('None' if h_left is None else float(h_left))} "
                f"right={('None' if h_right is None else float(h_right))} "
                f"gantry={float(gantry_pos):.3f} trolley={float(trolley_pos_val):.3f}",
                do_log
            )
            results.append(
                {
                    "row_index": int(row_idx),
                    "size": size_label,
                    "container_pos": (float(gantry_pos), float(trolley_pos_val), float(h_center)),
                    "tiers": {"total_tiers": int(total_tiers)},
                    "left_height": (None if h_left is None else float(h_left)),
                    "right_height": (None if h_right is None else float(h_right)),
                }
            )


        # 新增：引入TTL，合并“当前帧候选行”与“历史保持行”
        occupied_rows_20f = set()
        try:
            # 当前帧候选
            if hasattr(self, "_dual20_buf") and self._dual20_buf:
                for it in self._dual20_buf:
                    try:
                        rid = int(it.get("row_index", -1))
                        if 1 <= rid <= 6:
                            occupied_rows_20f.add(rid)
                            # 刷新TTL
                            self._dual20_row_ttl[rid] = int(self.DUAL20_TTL_FRAMES)
                    except Exception:
                        pass
            # 历史保持：TTL>0 的行也视为占用
            for rid, ttl in list(self._dual20_row_ttl.items()):
                if ttl > 0 and 1 <= int(rid) <= 6:
                    occupied_rows_20f.add(int(rid))
                # 递减TTL
                self._dual20_row_ttl[rid] = max(0, int(ttl) - 1)
            # 清理TTL已归零的键（可选，最小改动保留字典体量）
            # for rid in [k for k,v in self._dual20_row_ttl.items() if v<=0]:
            #     self._dual20_row_ttl.pop(rid, None)
        except Exception:
            occupied_rows_20f = set()

        empty_rows, conflict_map = self.check_empty_row(
            pts_cam_all,
            trolley_pose=trolley_pos,
            trolley_offset=self.TROLLEY_OFFSET,
            slot_size=slot_size,
            lane_width_m=self.LANE_WIDTH_M,
            x_center_world=self.X_Center_World,
            min_pts=self.MIN_IN,
            spread_max=self.Spread_Max,
            debug_print=do_log,
            row_center_offset=self.row_center_offset,
            cam_height=self.CAM_HEIGHT,
            empty_height=self.Empty_Height,
            ROW_POSITION_REFERENCE=self.ROW_POSITION_REFERENCE,
            occupied_rows_20f=occupied_rows_20f  # 新增：传入已被20尺占用的排
        )

        for row_data in (empty_rows or []):
            if not isinstance(row_data, dict):
                continue

            i = int(row_data["row_index"])  # 1..6
            z_med = float(row_data["z_med_center"])

            if z_med > self.Empty_Height:
                # 左右高度：唯一来源 compute_row_side_heights -> row_side_map
                h_left, h_right = row_side_map.get(i, (None, None))

                est_trolley_dir = float(self.ROW_POSITION_REFERENCE[i])
                _conditional_log(
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [empty_row] row={i} "
                    f"left={('None' if h_left is None else float(h_left))} "
                    f"right={('None' if h_right is None else float(h_right))} "
                    f"trolley_est={est_trolley_dir:.3f}",
                    do_log
                )
                results.append({
                    "row_index": int(i),
                    "size": slot_size,
                    "container_pos": (0.0, float(est_trolley_dir), 0.0),
                    "tiers": {"total_tiers": 0},
                    "left_height": (None if h_left is None else float(h_left)),
                    "right_height": (None if h_right is None else float(h_right)),
                })

	        # === 新增：row_index = 0，专门用来传场景最高高度 ===
        results.append(
            {
                "row_index": 0,
                "size": slot_size,
                "container_pos": (0.0, 0.0, float(scene_top_h)),
                "tiers": {"total_tiers": 0},
                "left_height": None,
                "right_height": None,
            })
        _conditional_log(
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [row0_top] top_height={float(scene_top_h):.3f}",
            do_log
        )
	                # ====== LiDAR 兜底：5/6 层只有点云没有视觉时的特殊输出 ======
        try:
            # 1) 已经有 5/6 层视觉结果的行，避免重复
            high_tier_rows_visual = set()
            for r in results:
                try:
                    tiers_v = int(r.get("tiers", {}).get("total_tiers", 0))
                    if tiers_v in (5, 6):
                        high_tier_rows_visual.add(int(r["row_index"]))
                except Exception:
                    continue

            # 记录“已经有 normal LiDAR 候选”的排号
            rows_with_normal_lidar = set()

	            # 2) normal_cands：点云候选 cc_cands_Yw（原有逻辑，不改结构）
            #    格式为 [(Yw, comp_h_center), ...]
            if cc_cands_Yw:
                for cand in cc_cands_Yw:
                    try:
                        yw, h_center = cand  # cand 是 (Yw, comp_h_center)
                        trolley_center = float(yw)
                        h_center = float(h_center)
                    except Exception:
                        continue

                    # 通过小车方向位置确定行号
                    row_idx = self._get_row_index(trolley_center, do_log=do_log)

                    # 行号异常直接跳过
                    if row_idx <= 0:
                        continue

                    # 如果这一排已经有 5/6 层视觉结果，就不再兜底
                    if row_idx in high_tier_rows_visual:
                        continue

                    # 用高度判断是不是 5/6 层
                    tiers_est = self.tiers_from_hcenter(h_center)
                    if tiers_est not in (5, 6):
                        continue

                    # 记录：这一排已经有 normal LiDAR 结果
                    rows_with_normal_lidar.add(row_idx)

                    # 3) 输出 LiDAR-only 的 5/6 层兜底结果：
                    #    - gantry_pos / trolley_pos 按你之前的结构给，
                    #      如果你想两者都置 0.0，也可以在这里改
                    h_left, h_right = row_side_map.get(int(row_idx), (None, None))
                    results.append({
                        "row_index": int(row_idx),
                        "size": slot_size,
                        "container_pos": (0.0, trolley_center, h_center),
                        "tiers": {"total_tiers": int(tiers_est)},
                        "left_height": (None if h_left is None else float(h_left)),
                        "right_height": (None if h_right is None else float(h_right)),
                    })

	            # 3) special_cands：cc_cands_Yw_special，只在 normal 没有该排时才兜底
            if cc_cands_Yw_special:
                for cand in cc_cands_Yw_special:
                    try:
                        yw, h_center = cand
                        trolley_center = float(yw)
                        h_center = float(h_center)
                    except Exception:
                        continue

                    row_idx = self._get_row_index(trolley_center, do_log=do_log)
                    if row_idx <= 0:
                        continue

                    # 有视觉 5/6 → 不用 LiDAR
                    if row_idx in high_tier_rows_visual:
                        continue

                    # normal_cands 已经给了这一排的 LiDAR 结果 → special 不允许替代、也不额外输出
                    if row_idx in rows_with_normal_lidar:
                        continue

                    tiers_est = self.tiers_from_hcenter(h_center)
                    if tiers_est not in (5, 6):
                        continue

                    # 只在 “normal 没有这一排” 的前提下输出 special
                    h_left, h_right = row_side_map.get(int(row_idx), (None, None))
                    results.append({
                        "row_index": int(row_idx),
                        "size": slot_size,
                        "container_pos": (0.0, trolley_center, h_center),  # 别用 0.0,0.0
                        "tiers": {"total_tiers": int(tiers_est)},
                        "left_height": (None if h_left is None else float(h_left)),
                        "right_height": (None if h_right is None else float(h_right)),
                    })


        except Exception as _e:
            if do_log:
                # print("[warn] high-tier LiDAR-only fallback failed:", _e)
                print("[警告] 高层仅雷达后备方案失败:", _e)  # 英文日志替换为中文


	        # 若存在双20候选，则按每排聚合（只保留左/右中更高的一个）
        if hasattr(self, "_dual20_buf") and self._dual20_buf:
            results.extend(self._aggregate_dual20_per_row(self._dual20_buf))
            self._dual20_buf = []  # 清空缓存

        # ====== return 前统一补齐 row_index=1..6 的冲突字段 ======
        if conflict_map is None:
            conflict_map = {}

        for r in results:
            try:
                rid = int(r.get("row_index", -1))
            except Exception:
                continue
            if 1 <= rid <= 6:
                info = conflict_map.get(rid, {"conflict_state": 1, "conflict_height": None})
                r["conflict_state"] = int(info.get("conflict_state", 1))
                r["conflict_height"] = info.get("conflict_height", None)

        if do_log:
            # --- 空输出原因分析 ---
            actual_results = [r for r in results if r.get("row_index", -1) != 0]
            if not actual_results:
                ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                # _conditional_log(f"\n[{ts}] [process_frame][EMPTY_OUTPUT_ANALYSIS] 本帧未识别到任何箱子或空排:", do_log)
                _conditional_log(f"\n[{ts}] [处理帧][空输出分析] 本帧未识别到任何箱子或空排:", do_log)  # 英文日志替换为中文
                _conditional_log(f"  > YOLO 检测框数量: {len(boxes) if 'boxes' in locals() else 'N/A'}", do_log)
                if 'boxes' in locals() and len(boxes) > 0:
                    _conditional_log(f"  > 提示：YOLO 框可能被过滤（中轴命中、点数不足、不完整等），请检查上方 [skip_xxx] 日志", do_log)

                empty_row_indices = [int(r["row_index"]) for r in (empty_rows or []) if isinstance(r, dict)]
                if empty_row_indices:
                    _conditional_log(f"  > check_empty_row 判定为空排但未进入最终结果: {empty_row_indices} (可能被 dual20 逻辑或其他过滤)", do_log)
                else:
                    # _conditional_log(f"  > check_empty_row 未能判定任何空排，请检查上方 [check_empty_row] 的 Reject/INTRUSION 原因", do_log)
                    _conditional_log(f"  > check_empty_row 未能判定任何空排，请检查上方 [空排检测] 的 Reject/INTRUSION 原因", do_log)  # 英文日志替换为中文
                _conditional_log("-" * 50, do_log)
            _conditional_log(str(results), do_log)
        return results

    # ---------- 行聚合（可选） ----------
    def renew_result(self, points: list[dict], img: np.ndarray, plc_info: dict, slot_size, do_log: bool = False):

        frame_res = self.process_frame({"lidar_groups": points, "img": img, "plc": plc_info, "slot_size": slot_size}, do_log=do_log)

        for res in frame_res:
            row_index = res.get("row_index", -1)
            if row_index == -1:
                continue

            key = f"{row_index}"

            # 1. 拿到这帧的中心位姿/高度
            gantry_pos = res.get("container_pos")[0]
            trolley_pos = res.get("container_pos")[1]
            center_h = res.get("container_pos")[2]

	            # 2. 拿到这帧左右高度（可能是 None）
            new_left_h = res.get("left_height")
            new_right_h = res.get("right_height")

            final_size = res.get("size")

            # 规则1：当该排处于“双20占用TTL”内，拒绝非 D20f 的覆盖（只接受 D20f）
            try:
                in_d20_ttl = False
                if hasattr(self, "_dual20_row_ttl"):
                    in_d20_ttl = int(self._dual20_row_ttl.get(int(row_index), 0)) > 0
            except Exception:
                in_d20_ttl = False
            if in_d20_ttl and str(final_size).strip().lower() != "d20f":
                if do_log:
                    try:
                        # print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [write_guard] row={int(row_index)} "
                        print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [写入保护] row={int(row_index)} "  # 英文日志替换为中文
                              f"in_d20_ttl -> reject non-D20f overwrite (size={final_size})")
                    except Exception:
                        pass
                continue

            # 规则2：当旧值与新值同为 D20f，仅在新高度显著更高(>D20_UPDATE_TOL)时才覆盖
            old_entry = self.row_res.get(key)
            if old_entry is not None:
                try:
                    old_size = str(old_entry.get("size", "")).strip().lower()
                    new_size = str(final_size).strip().lower()
                    if old_size == "d20f" and new_size == "d20f":
                        old_h = float(old_entry.get("height", 0.0))
                        tol = float(getattr(self, "D20_UPDATE_TOL", 0.2))
                        if not (float(center_h) > old_h + tol):
                            if do_log:
                                try:
                                    # print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [write_guard] row={int(row_index)} "
                                    _log_print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [写入保护] row={int(row_index)} "  # 英文日志替换为中文
                                          f"D20f keep old: new_h={float(center_h):.3f} old_h={old_h:.3f} tol={tol:.2f}")
                                except Exception:
                                    pass
                            continue
                except Exception:
                    pass

            # 5. 写回这排（原逻辑）
            # self.row_res[key] = {...}  # 原写回（注释保留）
            self.row_res[key] = {
                "size": final_size,
                "gantry_direction_pos": gantry_pos,
                "trolley_direction_pos": trolley_pos,
                "height": center_h,
                "left_height": new_left_h,
                "right_height": new_right_h,
            }

    def get_result(self):
        return self.row_res


class StackScanService:
    def __init__(self, config: StackScanSensorConfig):
        self._max_retries: int = 2
        self._input_queue = mp.Queue(maxsize=5)

        self._reset_event: Event = mp.Event()

        self._manager = mp.Manager()
        self._latest_result: DictProxy[Any, Any] = self._manager.dict()
        # 新增：按排清理缓存的跨进程指令列表（主进程写、子进程消费）
        self._drop_rows_cmd = self._manager.list()
        self.session_id = 0
        self._latest_result["session_id"] = self.session_id
        self._latest_result["rows"] = {}

        self._worker = mp.Process(
            target=self._worker_main,
            # 新增：把按排清理指令列表传给子进程
            args=(self._input_queue, self._reset_event, self._latest_result, self._drop_rows_cmd, config),
            daemon=True,
        )
        self._worker.start()
        print(f"启动堆场扫描计算进程 (PID: {self._worker.pid})")

    def get_result(self) -> Dict[str, Any]:
        """获取最新结果（非阻塞，返回副本）"""
        d = self._latest_result.copy()
        return {
            "session_id": d.get("session_id", 0),
            "rows": dict(d.get("rows", {})),  # 返回副本，避免外部修改共享对象
        }

    def input_data(self, data: Dict[str, Any]):
        points, img, plc_info, slot_size, do_log = (
            data.get("points"),
            data.get("img"),
            data.get("plc_info"),
            data.get("slot_size"),
            data.get("do_log", False),  # 新增：接收 do_log 参数，默认 False
        )
        item = (points, img, plc_info, slot_size, do_log)
        for _ in range(self._max_retries + 1):  # 初次尝试 + 重试次数
            try:
                self._input_queue.put_nowait(item)
                return
            except queue.Full:
                # 丢弃一个旧元素为新数据腾位
                try:
                    self._input_queue.get_nowait()
                except queue.Empty:
                    pass
        #print("[StackScanService] 警告: 队列已满, 丢弃数据!")

    def reset_res(self):
        # 1) 立刻清空可见视图（让读侧马上看到空）
        self.session_id += 1
        self._latest_result["session_id"] = self.session_id
        self._latest_result["rows"] = {}
        # 2) 通知子进程在下一帧开始前清空其内部累积
        # 使用 Event，不受队列容量影响
        self._reset_event.set()

    # 新增：最小改动——按排清理服务缓存，避免旧值在无任务抓箱后回流
    def drop_row_cache(self, row: int):
        try:
            row_i = int(row)
        except Exception:
            return
        if row_i <= 0:
            return

        row_key = str(row_i)
        try:
            # 新增：先清主进程可见共享结果（立刻生效）
            rows = dict(self._latest_result.get("rows", {}))
            # rows.pop(row_key, None)  # 原写法（注释保留）
            if row_key in rows:
                rows.pop(row_key, None)  # 新增：删除目标排旧缓存
                self._latest_result["rows"] = rows
        except Exception:
            pass

        try:
            # 新增：通知子进程同步清理 est.row_res，防止下一帧又把旧值写回共享区
            if row_i not in self._drop_rows_cmd:
                self._drop_rows_cmd.append(row_i)
        except Exception:
            pass

    def close(self):
        if self._worker.is_alive():
            self._worker.terminate()
            self._worker.join(timeout=1.0)
        if self._manager is not None:
            self._manager.shutdown()
            self._manager = None

    @staticmethod
    def _worker_main(
            input_queue: mp.Queue,
            reset_event: Event,
            shared_dict: Dict[str, Any],
            drop_rows_cmd,
            config: StackScanSensorConfig,
    ):
        """工作进程主循环"""

        # --- 优化：提取相机 ID 以区分输出文件 ---
        cam_id = next(iter(config.cameras.keys()))
        camera_config = config.cameras[cam_id]
        # --------------------------------------
        projector: LidarCameraProjector = LidarCameraProjector(
            K=camera_config.K,
            DIST_COEFFS=camera_config.D,
            w=config.model_defaults.image_W,
            h=config.model_defaults.image_H,
        )

        est: LidarPoseBoxEstimatorNoCfg = LidarPoseBoxEstimatorNoCfg(
            projector=projector, model_path=config.model_defaults.model,
            Extra_Change=camera_config.T,
            cam_height=camera_config.cam_height,
            trolley_offset=camera_config.trolley_offset,
            gantry_pos=camera_config.gantry_pos,
            row_match_threshold=camera_config.row_match_threshold,
            row_position_reference=camera_config.row_position_reference,
            x_center_world=camera_config.x_center_world,
            world_bias=camera_config.World_Bias,
            empty_height=camera_config.empty_height,
            h_side=camera_config.h_side,
            spread_max=camera_config.spread_max,
            # 侧带采样相关
            offset_m=camera_config.offset_m,
            half_w_m=camera_config.half_w_m,
            min_flank=camera_config.min_flank,
            # 其他
            min_in=camera_config.min_in,
            imgsz=config.model_defaults.imgsz,
            conf=config.model_defaults.conf,
            kpt_conf=config.model_defaults.kpt_conf,
            row_center_offset=camera_config.row_center_offset,
            lane_width_m=camera_config.lane_width_m,
            # 新增：传递相机 ID
            cam_id=cam_id,
        )

        current_sid = int(shared_dict.get("session_id", 0))

        # 新增：消费“按排清理缓存”指令
        def _apply_drop_rows():
            try:
                if not drop_rows_cmd:
                    return
                for row_i in list(drop_rows_cmd):
                    try:
                        key = str(int(row_i))
                    except Exception:
                        continue
                    # 新增：清理子进程内累计结果，避免旧值回流
                    est.row_res.pop(key, None)
                # 新增：清空已消费指令
                while len(drop_rows_cmd) > 0:
                    drop_rows_cmd.pop()
            except Exception:
                pass

        # 新增：仅读取当前待删排快照（不消费），用于写共享区前再次过滤，避免1帧旧值闪回
        def _peek_drop_row_keys() -> set[str]:
            out = set()
            try:
                for row_i in list(drop_rows_cmd):
                    try:
                        out.add(str(int(row_i)))
                    except Exception:
                        continue
            except Exception:
                pass
            return out

        while True:
            try:
                # 在每帧处理前检查重置标志
                if reset_event.is_set():
                    # 清空子进程累积状态
                    est.row_res.clear()
                    # 新增：清空双20相关状态，避免换列/换贝后TTL或候选残留影响新帧
                    try:
                        # if hasattr(est, "_dual20_buf"): pass  # 原逻辑不清空（注释保留）
                        if hasattr(est, "_dual20_buf"):
                            est._dual20_buf = []  # 新增：清空双20候选缓存
                        # if hasattr(est, "_dual20_row_ttl"): pass  # 原逻辑不清空（注释保留）
                        if hasattr(est, "_dual20_row_ttl"):
                            est._dual20_row_ttl.clear()  # 新增：清空双20占用TTL
                    except Exception:
                        pass
                    # 刷新本地会话号（主进程已递增）
                    current_sid = int(shared_dict.get("session_id", current_sid))
                    # 清空共享 rows
                    shared_dict["rows"] = {}
                    # 复位事件
                    reset_event.clear()

                # 新增：每帧处理前先应用一次“按排清理”指令
                _apply_drop_rows()

                # 阻塞获取数据
                data = input_queue.get()

                points, img, plc_info, slot_size, do_log = data

                # 处理数据
                est.renew_result(points, img, plc_info, slot_size, do_log=do_log)
                # 新增：双保险——计算完成后再消费一次删排指令，防止“删排发生在计算中途”导致旧值写回
                _apply_drop_rows()
                result = est.get_result()
                # 新增：双保险——写共享区前按当前待删排快照再过滤一次，彻底避免1帧闪回
                drop_keys = _peek_drop_row_keys()
                if drop_keys:
                    # result = dict(result)  # 原逻辑仅复制（注释保留）
                    result = {k: v for k, v in dict(result).items() if k not in drop_keys}  # 新增：过滤待删排
                # print("计算成功")

	                # 写入共享区（单键 rows，避免顶层混乱）
                # rows = dict(shared_dict.get("rows", {}))
                # rows.update(result)
                # shared_dict["rows"] = rows
                shared_dict["rows"] = dict(result)
                # 会话号兜底：确保写入的数据属于当前会话
                shared_dict["session_id"] = current_sid
            except Exception as e:
                print("=== 计算进程发生错误 ===")
                print(f"错误信息: {e}")  # 打印错误信息
                traceback.print_exc()

                continue
