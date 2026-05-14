from dataclasses import dataclass
import os
from queue import Queue
import threading
import time
import traceback
from typing import Optional

import cv2
import numpy as np

from algorithms_package.configs.algl_config_base import AlglGantryCollisionDetectConfig
from loguru._logger import Logger as _Logger
import open3d as o3d

from rtg_common_package.data_objects.enums.model_enum import ModelEnum

@dataclass
class DebugImageData:
    device_id: int
    img: np.ndarray
    model: ModelEnum
    detect_area: np.ndarray
    bboxes: list[tuple[int, int, int, int]]
    masks: list[np.ndarray]
    intersection_mask: list[np.ndarray] | np.ndarray
    crop_area: list[int]

class DebugService:
    def __init__(self, config: AlglGantryCollisionDetectConfig, device_name_map: dict[int, str], logger: _Logger):
        self.algl_config = config
        self.device_name_map = device_name_map
        self.logger = logger
        
        self.save_debug_dir = "./debug_img_save/gantry_collision_v2"
        self.debug_image_queue: Queue = Queue(maxsize=10)
        self.debug_lidar_queue: Queue = Queue(maxsize=10)
        
        self.debug_image_thread = threading.Thread(target=self._debug_image_saving_thread, daemon=True)
        self.debug_lidar_thread = threading.Thread(target=self._debug_lidar_saving_thread, daemon=True)

        if self.algl_config.DEBUG:
            self.debug_image_thread.start()
            self.debug_lidar_thread.start()

    def append_image(self, debug_image_data: DebugImageData):
        try:
            if not self.algl_config.DEBUG:
                return
            
            if self.debug_image_queue.qsize() >= self.debug_image_queue.maxsize:
                _ = self.debug_image_queue.get_nowait()
            self.debug_image_queue.put_nowait(debug_image_data)
        except Exception as e:
            self.logger.debug(f"Failed to append debug image data: {traceback.format_exc()}")

    def append_lidar(self, device_id: int, pcd: o3d.geometry.PointCloud, pcd_res: Optional[o3d.geometry.PointCloud] = None):
        try:
            if not self.algl_config.DEBUG:
                return
            
            if self.debug_lidar_queue.qsize() >= self.debug_lidar_queue.maxsize:
                _ = self.debug_lidar_queue.get_nowait()
            self.debug_lidar_queue.put_nowait((device_id, pcd, pcd_res))
        except Exception as e:
            self.logger.debug(f"Failed to append debug lidar data: {traceback.format_exc()}")

    def _debug_image_saving_thread(self):
        while True:
            try:
                if self.debug_image_queue.empty():
                    time.sleep(0.01)
                
                debug_image_data = self.debug_image_queue.get()
                self._save_debug_image_data(debug_image_data)
            except Exception as e:
                self.logger.debug(f"Failed to save debug image data: {traceback.format_exc()}")

    def _debug_lidar_saving_thread(self):
        while True:
            try:
                if self.debug_lidar_queue.empty():
                    time.sleep(0.01)
                
                device_id, pcd, pcd_res = self.debug_lidar_queue.get()
                self._save_debug_lidar_data(device_id, pcd, pcd_res)
            except Exception as e:
                self.logger.debug(f"Failed to save debug image data: {traceback.format_exc()}")

    def _save_debug_image_data(self, debug_image_data: DebugImageData):
        """
        保存调试图像数据
        """
        device_id = debug_image_data.device_id
        img = debug_image_data.img
        model = debug_image_data.model
        detect_area = debug_image_data.detect_area
        bboxes = debug_image_data.bboxes
        masks = debug_image_data.masks
        intersection_mask = debug_image_data.intersection_mask
        crop_area = debug_image_data.crop_area
        
        if img is None or img.size == 0:
            self.logger.warning(f"设备{device_id}图像为空，跳过调试图像保存")
            return
        
        # 先保存原图
        os.makedirs(self.save_debug_dir, exist_ok=True)
        save_path = self._get_path_by_device_id(device_id, model, "org")
        
        cv2.imwrite(save_path, img, [cv2.IMWRITE_JPEG_QUALITY, 30])  # type:ignore

        if len(crop_area) == 4:
            x1, y1, x2, y2 = crop_area
            img = img[y1:y2, x1:x2]

        cv2.polylines(img, [detect_area], True, (0, 255, 0), 2)

        # 在检测区域顶点添加小圆圈标记
        for point in detect_area:
            cv2.circle(img, tuple(point), 5, (0, 255, 0), -1)

        # 绘制检测框
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 3)

        # 绘制掩码（masks 为(N,2)轮廓点集合）

        if len(masks) > 0:
            contours = []
            for mask in masks:
                if mask is None or mask.size == 0:
                    continue
                contour = mask.reshape(-1, 1, 2)
                if contour.dtype != np.int32:
                    contour = contour.astype(np.int32)
                contours.append(contour)
            
            if contours:
                colored_mask = np.zeros_like(img, dtype=np.uint8)
                cv2.fillPoly(colored_mask, contours, color=(255, 0, 0))
                img = cv2.addWeighted(img, 1.0, colored_mask, 0.5, 0)
        
        if isinstance(intersection_mask, list):
            if len(intersection_mask) > 0:
                colored_intersection = np.zeros_like(img, dtype=np.uint8)
                contours = []
                for contour_points in intersection_mask:
                    if contour_points is None or contour_points.size == 0:
                        continue
                    if contour_points.ndim == 2 and contour_points.shape[1] == 2:
                        contour = contour_points.reshape(-1, 1, 2)
                    elif contour_points.ndim == 3 and contour_points.shape[1:] == (1, 2):
                        contour = contour_points
                    else:
                        continue
                    if contour.dtype != np.int32:
                        contour = contour.astype(np.int32)
                    contours.append(contour)

                if contours:
                    cv2.fillPoly(colored_intersection, contours, color=(0, 0, 255))
                    img = cv2.addWeighted(img, 1.0, colored_intersection, 0.7, 0)
        elif isinstance(intersection_mask, np.ndarray) and intersection_mask.size > 0:
            # 黄色表示交集区域
            colored_intersection = np.zeros_like(img, dtype=np.uint8)
            if intersection_mask.ndim == 2 and intersection_mask.shape[1] == 2:
                contour = intersection_mask.reshape(-1, 1, 2)
                if contour.dtype != np.int32:
                    contour = contour.astype(np.int32)
                cv2.fillPoly(colored_intersection, [contour], color=(0, 0, 255))
            elif intersection_mask.ndim == 3 and intersection_mask.shape[1:] == (1, 2):
                contour = intersection_mask
                if contour.dtype != np.int32:
                    contour = contour.astype(np.int32)
                cv2.fillPoly(colored_intersection, [contour], color=(0, 0, 255))
            else:
                if intersection_mask.shape[:2] == img.shape[:2]:
                    colored_intersection[intersection_mask > 0] = [0, 0, 255]
            img = cv2.addWeighted(img, 1.0, colored_intersection, 0.7, 0)

        # 画出检测到的物体位置再存一张
        save_path = self._get_path_by_device_id(device_id, model, "res")
        cv2.imwrite(save_path, img, [cv2.IMWRITE_JPEG_QUALITY, 30])  # type:ignore

    def _save_debug_lidar_data(self, device_id: int, pcd: o3d.geometry.PointCloud, pcd_res: Optional[o3d.geometry.PointCloud] = None):
        """
        保存调试点云数据
        
        :param self: self
        :param device_id: 设备ID
        :type device_id: int
        :param pcd: 点云数据
        :type pcd: o3d.geometry.PointCloud
        :param pcd_res: 处理后的点云数据
        :type pcd_res: Optional[o3d.geometry.PointCloud]
        """
        if pcd is not None:
            try:
                os.makedirs(self.save_debug_dir, exist_ok=True)
                o3d.io.write_point_cloud(
                    os.path.join(self.save_debug_dir, f"lidar_{device_id}.pcd"), pcd
                )
            except Exception as e:
                self.logger.error(f"写入debug PCD文件失败: lidar_{device_id}.pcd, 错误: {e}")
        if pcd_res is not None:
            try:
                os.makedirs(self.save_debug_dir, exist_ok=True)
                o3d.io.write_point_cloud(
                    os.path.join(self.save_debug_dir, f"lidar_{device_id}_res.pcd"), pcd_res
                )
            except Exception as e:
                self.logger.error(f"写入debug PCD结果文件失败: lidar_{device_id}_res.pcd, 错误: {e}")


    def _get_path_by_device_id(self, device_id: int, model: ModelEnum, suffix: str) -> str:
        device_name = self._get_device_name(device_id)
        filename = f"{device_name}_{suffix}.jpg" if len(suffix) > 0 else f"{device_name}.jpg"

        if model == ModelEnum.GANTRY_SIDE_TRUCK_SEG or model == ModelEnum.GANTRY_COLLISION_SEG:
            path = self.save_debug_dir
            if model == ModelEnum.GANTRY_SIDE_TRUCK_SEG:
                path = os.path.join(self.save_debug_dir, "side_truck_seg")
            else:
                path = os.path.join(self.save_debug_dir, "collision_seg")
            
            os.makedirs(path, exist_ok=True)
            return os.path.join(path, filename)
        elif model == ModelEnum.GANTRY_COLLISION:
            path = os.path.join(self.save_debug_dir, "collision_det")
            os.makedirs(path, exist_ok=True)
            return os.path.join(path, filename)
        else:
            return os.path.join(self.save_debug_dir, filename)
    
    def _get_device_name(self, device_id: int) -> str:
        return self.device_name_map.get(device_id, f"device({device_id})")