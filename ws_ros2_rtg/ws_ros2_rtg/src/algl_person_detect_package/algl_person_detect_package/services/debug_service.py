from dataclasses import dataclass
from datetime import datetime
import os
from queue import Queue
import threading
import time
import traceback
from typing import Any, Optional

import cv2
import numpy as np

from algorithms_package.configs.algl_config_base import AlglPersonDetectConfig
from loguru._logger import Logger as _Logger

from regex import F
from rtg_common_package.data_objects.enums.model_enum import ModelEnum

@dataclass
class DebugImageData:
    device_id: str
    img: Any
    track_ids: list[int]
    class_names: list[str]
    scores: list[float]
    bboxes: list[tuple[int, int, int, int]]
    has_persons: list[bool]
    move_distances: list[float]
    detect_area: dict[int, np.ndarray]
    detect_area_result: dict[int, bool]

class DebugService:
    def __init__(self, config: AlglPersonDetectConfig, save_debug_dir: str, device_name_map: dict[int, str], logger: _Logger):
        self.algl_config = config
        self.logger = logger
        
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
        track_ids = debug_image_data.track_ids
        class_names = debug_image_data.class_names
        scores = debug_image_data.scores
        bboxes = debug_image_data.bboxes
        has_persons = debug_image_data.has_persons
        move_distances = debug_image_data.move_distances
        detect_area = debug_image_data.detect_area
        detect_area_result = debug_image_data.detect_area_result

        if not detect_area:
            return

        # 绘制检测区域边界和标签
        for area_code, area_polygon in detect_area.items():
            self.draw_detect_area(img, area_polygon, detect_area_result.get(area_code, False))
        
        # 绘制检测框和标签
        for track_id, class_name, score, bbox, move_distance, has_person in zip(track_ids, class_names, scores, bboxes, move_distances, has_persons):  
            if class_name == 'person':
                is_in_area = False
                xo, yo = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
                for area_code, area_polygon in detect_area.items():
                    inside = cv2.pointPolygonTest(
                        area_polygon, (xo, yo), measureDist=False
                    )
                    if inside >= 0:
                        is_in_area = True
                        break
                self.draw_person_detect_box(img, track_id, class_name, score, bbox, move_distance, True if (is_in_area and has_person) else False)

        # 构建保存路径和文件名
        os.makedirs(self.save_debug_dir, exist_ok=True)
        device_name = self._get_device_name(int(device_id))
        save_path = os.path.join(self.save_debug_dir, f"{device_name}.jpg")

        # 保存图像
        cv2.imwrite(save_path, img, [cv2.IMWRITE_JPEG_QUALITY, 30])

    def draw_person_detect_box(self, image, track_id, class_name, cls_score, bbox: tuple[int, int, int, int], move_distance: float, has_person: bool):
        # 绘制颜色定义：
        # 红色(0,0,255) 
        # 黄色(0,255,255) 
        # 蓝色(255,0,0)
        color_list = [
            (0, 0, 255),
            (0, 255, 255),
            (255, 0, 0),
        ]

        x1, y1, x2, y2 = map(int, bbox)

        if has_person:
            color = color_list[0]  # 红色
        else:
            color = color_list[2]  # 蓝色
        
        content = f"{class_name}: {cls_score:.3f} move: {move_distance:.2f} ({track_id})"
        
        # 绘制检测框和标签
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=2)
        cv2.putText(image, content, (x1, y1-30), cv2.FONT_HERSHEY_COMPLEX, 0.7, color, thickness=2)

    def draw_detect_area(self, image, detect_area: np.ndarray, has_person: bool):
        """
        绘制检测区域边界，包括入侵检测区域
        绘制无人员检测标签
        """
        if detect_area is not None and len(detect_area) > 0:
            cv2.polylines(image, [detect_area], True, (0, 255, 0), 3)
            if not has_person:
                self.draw_no_person_label(image, detect_area)

    def draw_no_person_label(self, image, detect_area: np.ndarray):
        """
        在检测区域内绘制无人员检测标签（文字垂直+水平居中，字体自适应区域大小）
        """
        # 计算检测区域的质心（中心）
        M = cv2.moments(detect_area)
        if M["m00"] == 0:
            return image
        
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        
        # 计算检测区域的边界框，用于自适应字体大小
        x, y, w, h = cv2.boundingRect(detect_area)
        area_size = min(w, h)
        font_scale = max(0.4, area_size * 0.005) 
        thickness = max(1, int(font_scale * 2))
        
        # 计算文字的宽高，实现真正的居中
        text = "No Person Detected"
        (text_width, text_height), baseline = cv2.getTextSize(
            text, 
            cv2.FONT_HERSHEY_COMPLEX, 
            font_scale, 
            thickness
        )
    
        text_x = cX - text_width // 2
        text_y = cY + text_height // 2
        
        cv2.putText(
            image, 
            text, 
            (text_x, text_y), 
            cv2.FONT_HERSHEY_COMPLEX, 
            font_scale, 
            (0, 255, 0),  # 绿色文字
            thickness=thickness,
            lineType=cv2.LINE_AA
        )

    def _get_device_name(self, device_id: int) -> str:
        return self.device_name_map.get(device_id, f"device({device_id})")