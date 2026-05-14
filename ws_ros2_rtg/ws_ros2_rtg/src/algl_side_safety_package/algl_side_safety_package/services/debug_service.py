from datetime import datetime
import os
from queue import Queue
import threading
import time
import traceback
from typing import Any, Optional

import cv2
import numpy as np

from algl_side_safety_package.process_utils.points2img import Points2Img
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from loguru._logger import Logger as _Logger

from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from algl_side_safety_package.data_base import DebugImageData, LockResult, CabinSmashResult, TruckLiftResult

class DebugService:
    def __init__(self, config: AlglSideSafetyConfig, save_debug_dir: str, device_name_map: dict[int, str], logger: _Logger):
        self.algl_config = config
        self.logger = logger
        
        self.pt2img_convter = Points2Img()

        self.save_debug_dir = save_debug_dir
        self.device_name_map = device_name_map

        self.debug_image_queue: Queue = Queue(maxsize=10)
        
        self.debug_image_thread = threading.Thread(target=self._debug_image_saving_thread, daemon=True)

        if self.algl_config.DEBUG:
            self.debug_image_thread.start()

    def append_image(self, debug_image_data: DebugImageData):
        try:
            if not self.algl_config.DEBUG:
                return
            
            if self.debug_image_queue.qsize() >= self.debug_image_queue.maxsize:
                _ = self.debug_image_queue.get_nowait()
            self.debug_image_queue.put_nowait(debug_image_data)
        except Exception as e:
            self.logger.debug(f"Failed to append debug image data: {traceback.format_exc()}")

    def _debug_image_saving_thread(self):
        while True:
            try:
                if self.debug_image_queue.empty():
                    time.sleep(0.01)
                
                debug_image_data = self.debug_image_queue.get()
                self._save_debug_image_data(debug_image_data)
            except Exception as e:
                self.logger.debug(f"Failed to save debug image data: {traceback.format_exc()}")

    def _save_debug_image_data(self, debug_image_data: DebugImageData):
        device_id = debug_image_data.device_id
        img = debug_image_data.img
        lock_result = debug_image_data.lock_result
        cabin_smash_result = debug_image_data.cabin_smash_result
        truck_lift_result = debug_image_data.truck_lift_result

        lidar_key = None
        lidar_img = None

        if lock_result is not None:
            self._draw_lock_result(img, lock_result)
            lidar_key, lidar_img = self._draw_lidar_lock_buttons(img, lock_result)

        if cabin_smash_result is not None:
            self._draw_cabin_smash_result(img, cabin_smash_result)

        if truck_lift_result is not None:
            self._draw_truck_lift_result(img, truck_lift_result)
        
        # 构建保存路径和文件名
        os.makedirs(self.save_debug_dir, exist_ok=True)
        device_name = self._get_device_name(int(device_id))

        # 保存图像
        save_path = os.path.join(self.save_debug_dir, f"{device_name}.jpg")
        cv2.imwrite(save_path, img, [cv2.IMWRITE_JPEG_QUALITY, 50])

        # 雷达图像绘制
        if lidar_img is not None and lidar_key is not None:
            lidar_save_path = os.path.join(self.save_debug_dir, f"L{lidar_key}.jpg")
            cv2.imwrite(lidar_save_path, lidar_img, [cv2.IMWRITE_JPEG_QUALITY, 50])

    def _draw_lock_result(self, img: np.ndarray, lock_result: LockResult):
        for lock_button in lock_result.lock_buttons:
            x1, y1, x2, y2 = map(int, lock_button.bbox)
            img = cv2.rectangle(img, (x1, y1), (x2, y2), (0,0,255), 3)
        
        for keyhole in lock_result.keyholes:
            x1, y1, x2, y2 = map(int, keyhole.bbox)
            img = cv2.rectangle(img, (x1, y1), (x2, y2), (255,0,0), 3)

    def _draw_lidar_lock_buttons(self, img: np.ndarray, lock_result: LockResult) -> tuple[Optional[int], Optional[np.ndarray]]:
        if lock_result.lidar_pts is None or lock_result.lidar_key is None:
            return None, None
        
        if lock_result.lidar_lock_buttons is None or len(lock_result.lidar_lock_buttons) == 0:
            return None, None
        
        lidar_key = lock_result.lidar_key
        h, w = img.shape[:2]
        crop_points = self.pt2img_convter._crop_point(lidar_key, lock_result.lidar_pts)
        lidar_img = np.ones((h, w, 3), dtype=np.uint8)*255
        lidar_img = self.pt2img_convter.process_point2img(lidar_key, lidar_img, crop_points)

        for lock_button in lock_result.lidar_lock_buttons:
            x1, y1, x2, y2 = map(int, lock_button.bbox)
            img = cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,255), 3)
            inbox_points, inbox_pixels = self.pt2img_convter.get_points_in_box(lidar_key, crop_points, (x1, y1, x2, y2 ))
            lidar_img = self.pt2img_convter.process_point2img(lidar_key, lidar_img, inbox_points, color_mode=False)
            # # 效果强调的绘制，但用时长
            for i, pt in enumerate(inbox_pixels):
                x, y = int(pt[0]), int(pt[1])
                cv2.circle(lidar_img, (x, y), 3, (0,0,255), -1)
            self.logger.warning(f"lidar_lock_button {len(crop_points)}, {len(inbox_points)}, {np.mean(inbox_points[:, 2])}, {len(inbox_pixels)}")

        for keyhole in lock_result.keyholes:
            x1, y1, x2, y2 = map(int, keyhole.bbox)
            lidar_img = cv2.rectangle(lidar_img, (x1, y1), (x2, y2), (255,0,0), 3)

        return lidar_key, lidar_img

    def _draw_cabin_smash_result(self, img: np.ndarray, cabin_smash_result: CabinSmashResult):
        for truck_head, truck_offset in zip(cabin_smash_result.truck_heads, cabin_smash_result.truck_offsets):
            hd_x1, hd_y1, hd_x2, hd_y2 = map(int, truck_head.bbox)
            img = cv2.rectangle(img, (hd_x1, hd_y1), (hd_x2, hd_y2), (255,0,0), 3)

            x1, x2, x_range_l, x_range_r = truck_offset
            height, width = img.shape[:2]
            x1, x2 = max(x1, 0+1), min(x2, width-1) # 检查边界
            x1_i, x2_i = int(round(x1)), int(round(x2))
            x_range_l_i, x_range_r_i = int(round(x_range_l)), int(round(x_range_r))
            cv2.line(img, (x1_i, 0), (x1_i, height), (0, 255, 0), thickness=3)
            cv2.line(img, (x2_i, 0), (x2_i, height), (0, 255, 0), thickness=3)
            cv2.line(img, (x_range_l_i, 0), (x_range_l_i, height), (0, 0, 255), thickness=3)
            cv2.line(img, (x_range_r_i, 0), (x_range_r_i, height), (0, 0, 255), thickness=3)

    def _draw_truck_lift_result(self, img: np.ndarray, truck_lift_result: TruckLiftResult):
        class_color_map: dict[str, tuple[int, int, int]] = {
            "outside_guide": (0, 255, 0),
            "lock_body": (0, 165, 255),
            "outside_guide_lock": (255, 0, 255),
            "guide": (255, 255, 0),
            "lock_button": (0, 0, 255),
        }
        default_color = (255, 255, 255)
        occupied_text_rects: list[tuple[int, int, int, int]] = []
        if truck_lift_result.state == 1:
            h, w = img.shape[:2]
            alert_text = "TRUCK LIFT"
            alert_scale = 1.3
            alert_thickness = 4
            (tw, th), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, alert_scale, alert_thickness)
            cv2.putText(img, alert_text, (max(8, w - tw - 16), max(th + 8, 40)), cv2.FONT_HERSHEY_SIMPLEX, alert_scale, (0, 0, 255), alert_thickness, cv2.LINE_AA)

        def intersects(rect1: tuple[int, int, int, int], rect2: tuple[int, int, int, int]) -> bool:
            return not (rect1[2] < rect2[0] or rect2[2] < rect1[0] or rect1[3] < rect2[1] or rect2[3] < rect1[1])

        def place_text_origin(
            text: str,
            anchor_x: int,
            anchor_y: int,
            scale: float,
            thickness: int,
            candidate_offsets: list[tuple[int, int]],
            img_w: int,
            img_h: int,
        ) -> tuple[int, int, tuple[int, int, int, int], int]:
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            for ox, oy in candidate_offsets:
                x = anchor_x + ox
                y = anchor_y + oy
                x = max(4, min(img_w - tw - 4, x))
                y = max(th + 8, min(img_h - 6, y))
                rect = (x - 2, y - th - base - 2, x + tw + 2, y + base + 2)
                if not any(intersects(rect, used) for used in occupied_text_rects):
                    return x, y, rect, tw

            x = max(4, min(img_w - tw - 4, anchor_x))
            y = max(th + 8, min(img_h - 6, anchor_y))
            rect = (x - 2, y - th - base - 2, x + tw + 2, y + base + 2)
            return x, y, rect, tw

        for track_data in truck_lift_result.tracks:
            img_h, img_w = img.shape[:2]
            x1, y1, x2, y2 = map(int, track_data.bbox)
            x_center = int(track_data.x)
            y_center = int(track_data.y)
            y_min = float(track_data.y_min)
            y_max = float(track_data.y_max)
            class_color = class_color_map.get(track_data.class_name, default_color)

            # 当前检测框（实线）
            cv2.rectangle(img, (x1, y1), (x2, y2), class_color, 4)

            box_w = max(1, x2 - x1)
            box_h = max(1, y2 - y1)
            half_w = box_w // 2
            half_h = box_h // 2

            ymin_center = (x_center, int(round(y_min)))
            ymax_center = (x_center, int(round(y_max)))

            ymin_box = (
                ymin_center[0] - half_w,
                ymin_center[1] - half_h,
                ymin_center[0] + half_w,
                ymin_center[1] + half_h,
            )
            ymax_box = (
                ymax_center[0] - half_w,
                ymax_center[1] - half_h,
                ymax_center[0] + half_w,
                ymax_center[1] + half_h,
            )

            # y_min/y_max 对应中心位置的参考框（虚线）
            self._draw_dashed_rect(img, ymin_box, class_color, thickness=3, dash_len=10, gap_len=6)
            self._draw_dashed_rect(img, ymax_box, class_color, thickness=3, dash_len=10, gap_len=6)

            # 当前中心点到y_min/y_max中心点连线
            cv2.line(img, (x_center, y_center), ymin_center, class_color, 2)
            cv2.line(img, (x_center, y_center), ymax_center, class_color, 2)
            cv2.circle(img, (x_center, y_center), 4, class_color, -1)

            dist_to_ymin = abs(y_center - ymin_center[1])
            dist_to_ymax = abs(ymax_center[1] - y_center)

            # 文字位置：d_min贴近y_min参考框上方，d_max贴近y_max参考框下方，避免与类名重叠
            dmin_x = max(4, ymin_box[0])
            dmin_y = max(22, ymin_box[1] - 10)
            dmax_x = max(4, ymax_box[0])
            dmax_y = min(img_h - 8, ymax_box[3] + 24)

            # 距离文本
            dmin_text = f"d_min={dist_to_ymin}px"
            dmax_text = f"d_max={dist_to_ymax}px"
            dmin_tx, dmin_ty, dmin_rect, _ = place_text_origin(dmin_text, dmin_x, dmin_y, 0.8, 2, [(0, 0), (0, -22), (0, 22), (40, 0), (-40, 0)], img_w, img_h)
            occupied_text_rects.append(dmin_rect)
            cv2.putText(img, dmin_text, (dmin_tx, dmin_ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, class_color, 2, cv2.LINE_AA)

            dmax_tx, dmax_ty, dmax_rect, _ = place_text_origin(dmax_text, dmax_x, dmax_y, 0.8, 2, [(0, 0), (0, 22), (0, -22), (40, 0), (-40, 0)], img_w, img_h)
            occupied_text_rects.append(dmax_rect)
            cv2.putText(img, dmax_text, (dmax_tx, dmax_ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, class_color, 2, cv2.LINE_AA)

            # 类别 + 分数 + track_id
            label = f"id:{track_data.track_id} {track_data.class_name} {track_data.score:.2f}"
            label_tx, label_ty, label_rect, _ = place_text_origin(label, x2 + 10, y1 + 28, 0.9, 3, [(0, 0), (0, 28), (0, -28), (0, 56), (0, -56)], img_w, img_h)
            occupied_text_rects.append(label_rect)
            cv2.putText(img, label, (label_tx, label_ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, class_color, 3, cv2.LINE_AA)

    @staticmethod
    def _draw_dashed_rect(
        img: np.ndarray,
        rect: tuple[int, int, int, int],
        color: tuple[int, int, int],
        thickness: int = 2,
        dash_len: int = 8,
        gap_len: int = 6,
    ):
        x1, y1, x2, y2 = rect
        h, w = img.shape[:2]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            return

        def draw_dashed_line(p1: tuple[int, int], p2: tuple[int, int]):
            x_start, y_start = p1
            x_end, y_end = p2
            if x_start == x_end:
                step = dash_len + gap_len
                y = y_start
                while y < y_end:
                    y_dash_end = min(y + dash_len, y_end)
                    cv2.line(img, (x_start, y), (x_end, y_dash_end), color, thickness)
                    y += step
            else:
                step = dash_len + gap_len
                x = x_start
                while x < x_end:
                    x_dash_end = min(x + dash_len, x_end)
                    cv2.line(img, (x, y_start), (x_dash_end, y_end), color, thickness)
                    x += step

        draw_dashed_line((x1, y1), (x2, y1))
        draw_dashed_line((x1, y2), (x2, y2))
        draw_dashed_line((x1, y1), (x1, y2))
        draw_dashed_line((x2, y1), (x2, y2))

    def _get_device_name(self, device_id: int) -> str:
        return self.device_name_map.get(device_id, f"device({device_id})")