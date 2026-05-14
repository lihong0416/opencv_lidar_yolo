#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from ultralytics import YOLO
import numpy as np
import cv2
from pathlib import Path
import json
import matplotlib.pyplot as plt
from typing import Optional


class LidarCameraProjector:
    """
    负责：去畸变、雷达到相机系变换、投影，以及点云在图像上的可视化。
    """

    def __init__(self,
                 T_lidar_to_cam: np.ndarray,
                 K: np.ndarray,
                 DIST_COEFFS: np.ndarray,
                 w: int,
                 h: int):
        self.T_lidar_to_cam = np.asarray(T_lidar_to_cam, dtype=np.float32)
        self.K = np.asarray(K, dtype=np.float32)
        self.DIST_COEFFS = np.asarray(DIST_COEFFS, dtype=np.float32)
        self.w = int(w)
        self.h = int(h)

        # 去畸变用的新相机矩阵与映射表
        self.new_K, _ = cv2.getOptimalNewCameraMatrix(self.K, self.DIST_COEFFS, (self.w, self.h), alpha=0)
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.DIST_COEFFS, np.eye(3, dtype=np.float32), self.new_K, (self.w, self.h), cv2.CV_32FC1
        )

    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        return cv2.remap(image, self.map1, self.map2, cv2.INTER_LINEAR)

    @staticmethod
    def _transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32)
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])  # N x 4
        pts_cam = (T @ pts_h.T).T  # N x 4
        return pts_cam[:, :3]

    def project_points(self, points: np.ndarray):
        """
        返回:
          points_cam: Nx3 (X,Y,Z) 相机系
          projected:  Nx2 (u,v) 像素
          valid:      N 布尔掩码（在图像内且 Z>0）
        """
        points_cam = self._transform_points(points, self.T_lidar_to_cam)
        projected, _ = cv2.projectPoints(points_cam, np.zeros(3), np.zeros(3), self.new_K, np.zeros(5))
        projected = projected.reshape(-1, 2)
        valid = (
            (projected[:, 0] >= 0) & (projected[:, 0] < self.w) &
            (projected[:, 1] >= 0) & (projected[:, 1] < self.h) &
            (points_cam[:, 2] > 0)
        )
        return points_cam, projected, valid

    def visualize_point_cloud_projection(self,
                                         image: np.ndarray,
                                         points: np.ndarray,
                                         point_size: int = 2,
                                         show_depth: bool = True) -> np.ndarray:
        """
        在去畸变图像上绘制点云投影（可按深度着色）
        """
        undistorted = self.undistort_image(image)
        vis_img = undistorted.copy()

        points_cam, projected, valid = self.project_points(points)
        projected = projected[valid].astype(int)
        points_cam = points_cam[valid]

        if show_depth and len(points_cam) > 0:
            z_vals = points_cam[:, 2]
            z_min, z_max = np.percentile(z_vals, 5), np.percentile(z_vals, 95)
            z_norm = np.clip((z_vals - z_min) / (z_max - z_min + 1e-6), 0, 1)
            cmap = plt.cm.jet(z_norm)[:, :3]           # RGB, [0,1]
            colors = (cmap[:, ::-1] * 255).astype(np.uint8)  # BGR
        else:
            colors = np.tile(np.array([[0, 255, 0]], dtype=np.uint8), (len(projected), 1))

        h, w = vis_img.shape[:2]
        for (u, v), color in zip(projected, colors):
            if 0 <= u < w and 0 <= v < h:
                cv2.circle(vis_img, (u, v), point_size, color.tolist(), -1)
        return vis_img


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
    def classify_20_40_by_ratio(box_xyxy):
        x1, y1, x2, y2 = map(float, box_xyxy)
        w = max(1.0, abs(x2 - x1))
        h = max(1.0, abs(y2 - y1))
        ratio = w / h
        return ("40f" if abs(ratio - 5.0) < abs(ratio - 2.5) else "20f"), float(ratio)

    @staticmethod
    def has_invalid_kpt(kpts_xy, kpts_conf, eps=1e-6, kpt_conf_th=0.5):
        K = len(kpts_xy)
        if K == 0:
            return True
        for (x, y) in kpts_xy:
            if abs(float(x)) <= eps and abs(float(y)) <= eps:
                return True
        if kpts_conf is not None and len(kpts_conf) == K and kpt_conf_th > 0:
            for c in kpts_conf:
                try:
                    if float(c) < kpt_conf_th:
                        return True
                except Exception:
                    continue
        return False

    @staticmethod
    def midline_hits_box_xrange(box_xyxy, mid_x: float) -> bool:
        x1, _, x2, _ = map(float, box_xyxy)
        xmin, xmax = min(x1, x2), max(x1, x2)
        return (mid_x >= xmin) and (mid_x <= xmax)

    @staticmethod
    def _auto_unit_meter(pts: np.ndarray) -> np.ndarray:
        m = float(np.median(np.linalg.norm(pts, axis=1)))
        if m > 1e4:
            print("[UNIT] assume mm → m, scale 1e-3")
            return pts.astype(np.float32) * 1e-3
        elif m > 1e2:
            print("[UNIT] assume cm → m, scale 1e-2")
            return pts.astype(np.float32) * 1e-2
        else:
            print("[UNIT] assume already meters")
            return pts.astype(np.float32)

    # ---------- 位置换算 & 行匹配 ----------
    def _convert_pos(self, pos_cam_xyz: np.ndarray, trolley_pos: float):
        X, Y, Z = float(pos_cam_xyz[0]), float(pos_cam_xyz[1]), float(pos_cam_xyz[2])
        gantry_direction_pos = -X
        trolley_direction_pos = float(trolley_pos) - Y + self.TROLLEY_OFFSET
        height = self.CAM_HEIGHT - Z
        return gantry_direction_pos, trolley_direction_pos, height

    def _get_row_index(self, trolley_pos_val: float):
        distances = np.abs(self.ROW_POSITION_REFERENCE - float(trolley_pos_val))
        min_idx = int(np.argmin(distances))
        return min_idx if distances[min_idx] <= float(self.ROW_MATCH_THRESHOLD) else -1

    # ---------- 层数（floor((h+0.2)/2.6)） ----------
    @staticmethod
    def tiers_from_hcenter(h_center: float) -> int:
        if not np.isfinite(h_center) or h_center <= 0:
            return 0
        return int(np.floor((h_center + 0.2) / 2.6))

    # ---------- 初始化 ----------
    def __init__(self,
                 projector: LidarCameraProjector,
                 model_path: str,
                 *,
                 cam_height: float = 24.3,
                 trolley_offset: float = 3.94,
                 row_position_reference: Optional[np.ndarray] = None,
                 row_match_threshold: float = 30.0,
                 # 左右采样窗口参数
                 offset_m: float = 3.0,
                 half_w_m: float = 1.0,
                 half_h_m: float = 0.1,
                 min_flank: int = 10,
                 # 其他
                 min_in: int = 30,
                 imgsz: int = 640,
                 conf: float = 0.25,
                 kpt_conf: float = 0.5,
                 device: str = None):
        self.proj = projector
        self._yolo = YOLO(str(model_path))

        self.CAM_HEIGHT = float(cam_height)
        self.TROLLEY_OFFSET = float(trolley_offset)
        self.ROW_POSITION_REFERENCE = (
            np.array(row_position_reference, dtype=np.float32)
            if row_position_reference is not None
            else np.array([0.54, 3.51, 6.47, 9.28, 12.03, 14.91, 17.87], dtype=np.float32)
        )
        self.ROW_MATCH_THRESHOLD = float(row_match_threshold)

        # 左右采样窗口
        self.OFFSET_M = float(offset_m)
        self.HALF_W_M = float(half_w_m)
        self.HALF_H_M = float(half_h_m)
        self.MIN_FLANK = int(min_flank)

        # 其他
        self.MIN_IN = int(min_in)
        self.IMGSZ = int(imgsz)
        self.CONF = float(conf)
        self.KPT_CONF = float(kpt_conf)
        self.DEVICE = device

        self.row_res = {}

    # ---------- 处理一帧 ----------
    def process_frame(self, inputs: dict):
        """
        inputs = {'points': Nx3, 'img': HxWx3 BGR, 'plc': {'trolley_pos': float}}
        返回 list[dict]
        """
        assert 'points' in inputs and 'img' in inputs
        img = inputs['img']
        points = inputs['points']
        plc = inputs.get('plc', None)
        trolley_pos = plc.get('trolley_pos') if plc is not None else None

        # 去畸变图用于推理 & 叠加
        img_ud = self.proj.undistort_image(img)

        # 点云单位自适配 & 投影
        pts_lidar_m = self._auto_unit_meter(points)
        pts_cam_all, uv_all, valid = self.proj.project_points(pts_lidar_m)
        pts_cam_all = pts_cam_all[valid]
        uv_all = uv_all[valid]

        H, W = img_ud.shape[:2]
        mid_x = W * 0.5

        # YOLO 推理（Pose）
        r = self._yolo.predict(
            source=img_ud, imgsz=self.IMGSZ, conf=self.CONF,
            device=self.DEVICE, verbose=False, save=False
        )[0]
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        kpts_xy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else np.zeros((0, 0, 2))
        kpts_conf_all = (r.keypoints.conf.cpu().numpy()
                         if (r.keypoints is not None and r.keypoints.conf is not None)
                         else None)

        results = []
        u_all, v_all = uv_all[:, 0], uv_all[:, 1]
        zpos = (pts_cam_all[:, 2] > 0)

        fx, fy = self.proj.new_K[0, 0], self.proj.new_K[1, 1]
        cx, cy = self.proj.new_K[0, 2], self.proj.new_K[1, 2]

        for i in range(len(boxes)):
            # 关键点与中轴过滤
            kxy = kpts_xy[i] if len(kpts_xy) > i else []
            kcf = (kpts_conf_all[i] if (kpts_conf_all is not None and len(kpts_conf_all) > i) else None)
            if self.has_invalid_kpt(kxy, kcf, kpt_conf_th=self.KPT_CONF):
                continue
            if not self.midline_hits_box_xrange(boxes[i], mid_x):
                continue

            # 框内点
            x1, y1, x2, y2 = map(float, boxes[i])
            in_mask = (u_all >= x1) & (u_all <= x2) & (v_all >= y1) & (v_all <= y2) & zpos
            in_pts = pts_cam_all[in_mask]
            if in_pts.shape[0] < self.MIN_IN:
                continue

            # 标注 20/40
            size_label, aspect_ratio = self.classify_20_40_by_ratio(boxes[i])

            # 中心高度（由 Z 中位）
            z_med = self.robust_median(in_pts[:, 2])
            h_center = self.CAM_HEIGHT - z_med

            # 层数（floor((h+0.2)/2.6)）
            total_tiers = self.tiers_from_hcenter(h_center)

            # —— 左右高度（用点云算的 z_plane：z_plane = z_med）
            z_plane = float(max(1e-3, z_med))
            v_mid = 0.5 * (y1 + y2)

            # 像素边界在 z_plane 的 X 边界
            X_left_edge  = (x1 - cx) * z_plane / fx
            X_right_edge = (x2 - cx) * z_plane / fx
            Y_center = (v_mid - cy) * z_plane / fy

            # 左右采样中心（在相机系 X 方向各偏移 offset_m）
            XcL = X_left_edge  - self.OFFSET_M
            XcR = X_right_edge + self.OFFSET_M

            # 窗口筛点
            X, Y, Z = pts_cam_all[:, 0], pts_cam_all[:, 1], pts_cam_all[:, 2]
            left_mask  = (np.abs(X - XcL) <= self.HALF_W_M) & (np.abs(Y - Y_center) <= self.HALF_H_M) & zpos
            right_mask = (np.abs(X - XcR) <= self.HALF_W_M) & (np.abs(Y - Y_center) <= self.HALF_H_M) & zpos

            # 左右高度：不足 min_flank 则返回 None（不回退中心）
            h_left: Optional[float] = None
            h_right: Optional[float] = None
            if np.count_nonzero(left_mask) >= self.MIN_FLANK:
                zL = self.robust_median(Z[left_mask]); h_left = self.CAM_HEIGHT - zL
            if np.count_nonzero(right_mask) >= self.MIN_FLANK:
                zR = self.robust_median(Z[right_mask]); h_right = self.CAM_HEIGHT - zR

            # 位置（相机系鲁棒中位）
            Xc = self.robust_median(in_pts[:, 0])
            Yc = self.robust_median(in_pts[:, 1])
            Zc = self.robust_median(in_pts[:, 2])
            container_pos = np.array([Xc, Yc, Zc], dtype=np.float32)

            item = {
                "box_xyxy": boxes[i].tolist(),
                "size": size_label,
                "aspect_ratio_w_over_h": aspect_ratio,
                "container_pos": container_pos.tolist(),
                "tiers": {"total_tiers": int(total_tiers)},
                "height": float(h_center),
                "left_height": (None if h_left is None else float(h_left)),
                "right_height": (None if h_right is None else float(h_right)),
            }

            if trolley_pos is not None:
                gpos, tpos, _ = self._convert_pos(container_pos, trolley_pos)
                row_idx = self._get_row_index(tpos)
                item.update({
                    "gantry_direction_pos": float(gpos),
                    "trolley_direction_pos": float(tpos),
                    "row_index": int(row_idx)   # 0-based
                })

            results.append(item)

        return results

    # ---------- 行聚合（可选） ----------
    def renew_result(self, points: np.ndarray, img: np.ndarray, plc_info: dict):
        frame_res = self.process_frame({'points': points, 'img': img, 'plc': plc_info})
        for res in frame_res:
            row_index = res.get("row_index", -1)
            if row_index == -1:
                continue
            self.row_res[f'{row_index}'] = {
                'size': res.get('size'),
                'gantry_direction_pos': res.get('gantry_direction_pos'),
                'trolley_direction_pos': res.get('trolley_direction_pos'),
                'height': res.get('height'),
                'left_height': res.get('left_height'),   # 允许为 None
                'right_height': res.get('right_height')  # 允许为 None
            }

    def get_result(self):
        return self.row_res

    # ---------- 保存点云配准叠加图 ----------
    def save_projection_overlay(self, img_path: str, pcd_points: np.ndarray, out_path: str,
                                point_size: int = 2, show_depth: bool = True):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        assert img is not None, f"Cannot read image: {img_path}"
        pts_m = self._auto_unit_meter(pcd_points)
        vis = self.proj.visualize_point_cloud_projection(img, pts_m, point_size=point_size, show_depth=show_depth)
        out_path = str(out_path)
        cv2.imwrite(out_path, vis)
        return out_path

    # ---------- 一键运行（保存叠加图、JSON、点云叠加图） ----------
    def run(self, img_path: str, pcd_points: np.ndarray, out_dir: str, plc_info: dict,
            save_image: bool = True, save_json: bool = True, save_pcd_overlay: bool = True):
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

        # 去畸变图
        src = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        assert src is not None, f"Cannot read image: {img_path}"
        img_ud = self.proj.undistort_image(src)

        # 推理结果
        frame_list = self.process_frame({'points': pcd_points, 'img': img_ud, 'plc': plc_info})

        # 在去畸变图上绘制结果
        canvas = img_ud.copy()
        for item in frame_list:
            x1, y1, x2, y2 = map(int, item["box_xyxy"])
            size = item.get("size", "other")
            row_index = item.get("row_index", -1)  # 0-based
            tier = (item["tiers"]["total_tiers"] if item.get("tiers") else 0)
            color = (0, 255, 0) if size == "40f" else (0, 165, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            hC = item.get("height", None)
            hL = item.get("left_height", None)
            hR = item.get("right_height", None)
            label = f"row={row_index} | tier={tier} | {size} | C={hC:.2f}"
            # 左右可能为 None
            if hL is not None:
                label += f" | L={hL:.2f}"
            else:
                label += " | L=None"
            if hR is not None:
                label += f" | R={hR:.2f}"
            else:
                label += " | R=None"

            cv2.putText(canvas, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        out_img = str(Path(out_dir) / "overlay.jpg")
        out_json = str(Path(out_dir) / "result.json")
        out_pcd = str(Path(out_dir) / "overlay_pcd.jpg")

        if save_image:
            cv2.imwrite(out_img, canvas)
        if save_json:
            Path(out_json).write_text(json.dumps(frame_list, ensure_ascii=False, indent=2), encoding="utf-8")
        if save_pcd_overlay:
            self.save_projection_overlay(img_path, pcd_points, out_pcd, point_size=2, show_depth=True)

        return frame_list, (out_img if save_image else None), (out_json if save_json else None), (out_pcd if save_pcd_overlay else None)
