from dataclasses import dataclass
import time
import cv2
import numpy as np
from collections import deque

from rtg_common_package.action_util import OnnxDetectionResult
from algorithms_package.configs.algl_config_base import AlglGantryCollisionDetectConfig
from algl_gantry_collision_detect_package.utils.segment_util_v2 import check_intersection_area_and_points

from rtg_common_package.action_util import ActionUtil

from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from loguru._logger import Logger as _Logger
import threading

@dataclass
class CameraSideResult:
    frame_id: str
    stamp_ns: int
    obj_in_area: bool
    has_person: bool
    confidence: float
    object_type: str
    intersection_area: int
    intersection_points: list[np.ndarray]
    intersection_ratio: float

class CameraSideService:
    def __init__(self, config: AlglGantryCollisionDetectConfig, logger: _Logger, window_size:int = 5):
        self.algl_config = config
        self.logger = logger

        # 分割模型，相交面积阈值
        self.area_threshold_config = {
            "truck": 0.01,  # 集卡相交面积比例
            "van": 0.05,    # 工程车相交面积比例
        }

        # 检测结果缓存窗口大小, 用于平滑结果，默认5帧
        self.window_size = window_size
        self.camera_result_map: dict[int, dict[ModelEnum, deque[CameraSideResult]]] = {}
        self.camera_result_map_lock = threading.Lock()

    def clear_cache(self):
        """清除检测结果缓存"""
        self.camera_result_map.clear()

    def camera_segment_process(self, result: OnnxDetectionResult) -> CameraSideResult:
        frame_id: str = ActionUtil.extract_frame_id(result.frame_id)
        device_id: int = result.device_id
        detect_area: list = self.algl_config.SIDE_DETECT_TRUCK_AREA.get(str(device_id), [])
        region_polygon: np.ndarray = np.asarray(detect_area).reshape(-1, 2)


        obj_in_area: bool = False
        confidence: float = 0.0
        max_intersection_area: int = 0
        max_total_seg_area: int = 0
        intersection_points: list[np.ndarray] = []
        intersection_ratio: float = 0.0

        total_seg_area: int = 0
        intersection_area: int = 0
        contour_points_list: list[np.ndarray] = []
        for class_name, score, (x1, y1, x2, y2), mask in zip(result.class_names, result.scores, result.bboxes, result.masks):
            if class_name not in self.area_threshold_config.keys():
                continue
            
            total_seg_area, intersection_area, contour_points_list = check_intersection_area_and_points(mask, region_polygon)
            intersection_ratio = intersection_area / total_seg_area if total_seg_area > 0 else 0.0

            if intersection_ratio > self.area_threshold_config.get(class_name, 0):
                obj_in_area = True
                confidence = score
                if intersection_area > max_intersection_area:
                    max_intersection_area = intersection_area
                    max_total_seg_area = total_seg_area
                    intersection_points = contour_points_list

        if not obj_in_area and intersection_area > 0 and contour_points_list is not None:
            # 即使不在区域内，但如果有相交面积，也记录一下最大的相交面积和对应的轮廓点，供后续分析使用
            max_intersection_area = intersection_area
            intersection_points = contour_points_list

        if obj_in_area:
            self.logger.debug(f"camera side truck result - Device: {device_id}, Frame: {frame_id}, ObjInArea: {obj_in_area}, Confidence: {confidence:.3f}, IntersectionArea: {intersection_area}, IntersectionRatio: {intersection_ratio:.3f}, ObjectType: {class_name}")

        camera_result = CameraSideResult(
            frame_id=frame_id,
            stamp_ns=result.stamp_ns,
            obj_in_area=obj_in_area,
            has_person=False,
            confidence=confidence,
            object_type="truck",
            intersection_area=max_intersection_area,
            intersection_points=intersection_points,
            intersection_ratio=intersection_ratio
        )

        with self.camera_result_map_lock:
            self._push_camera_result(device_id, ModelEnum.GANTRY_SIDE_TRUCK_SEG, camera_result)
        return camera_result

    def get_compact_camera_result(self, device_id: int) -> CameraSideResult:
        """获取相机检测结果的综合表示形式"""
        final_result = None

        with self.camera_result_map_lock:
            if self.camera_result_map[device_id].get(ModelEnum.GANTRY_SIDE_TRUCK_SEG) is None:
                final_result = None
            else:
                camera_results = self.camera_result_map[device_id][ModelEnum.GANTRY_SIDE_TRUCK_SEG]
                final_result = next((result for result in reversed(camera_results) if result.obj_in_area), None)

        return final_result or CameraSideResult(
            frame_id="",
            stamp_ns=0,
            obj_in_area=False,
            has_person=False,
            confidence=0.0,
            object_type="",
            intersection_area=0,
            intersection_points=[],
            intersection_ratio=0.0
        )

    def _push_camera_result(self, device_id:int, model:ModelEnum, camera_result:CameraSideResult):
        if self.camera_result_map.get(device_id) is None:
            self.camera_result_map[device_id] = {}

        if self.camera_result_map[device_id].get(model) is None:
            self.camera_result_map[device_id][model] = deque(maxlen=self.window_size)

        self.camera_result_map[device_id][model].append(camera_result)