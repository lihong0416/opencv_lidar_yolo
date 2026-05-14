from abc import abstractmethod
from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Optional
from algorithms_package.configs.algl_config_base import AlglPersonDetectConfig
from loguru._logger import Logger as _Logger

import cv2
import numpy as np
from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from rtg_common_package.action_util import ActionUtil, OnnxDetectionResult
from torch import Any
from rtg_algorithm_interfaces.msg import FixedFrameId
import threading

@dataclass
class CameraPersonResult:
    frame_id: FixedFrameId
    stamp_ns: int
    device_id: int
    has_person: bool
    confidence: float
    object_type: str
    detect_area: Optional[np.ndarray]
    track_ids: list[int]
    class_names: list[str]
    scores: list[float]
    bboxes: list[tuple[int, int, int, int]]  # (x1, y1, x2, y2)
    has_persons: list[bool]
    move_distances: list[float]

class PersonServiceBase:
    """人员检测服务基类，提供相机检测结果处理的基础功能，主要包括检测区域管理、结果缓存和平滑处理等功能"""
    def __init__(self, algl_config: AlglPersonDetectConfig, logger: _Logger, window_size:int = 5, enable_tracker:bool = True, spreader_node: bool = False):
        self.algl_config = algl_config
        self.logger = logger

        # 检测结果缓存窗口大小, 用于平滑结果，默认5帧
        self.window_size = window_size
        # 检测结果存储 device_id -> area_code-> deque[CameraPersonResult]
        self.device_result_map: dict[int, dict[int, deque[CameraPersonResult]]] = {}

        # 是否启用跟踪器进行静止检测，启用后会基于历史位置判断物体是否静止
        self.enable_tracker = enable_tracker  # 是否启用追踪器
        self.is_spreader_node = spreader_node  #是否启用spreader_node

        # 存储跟踪对象的历史位置 - 存储中心点坐标和时间戳 {track_id: [(x, y, timestamp), (x, y, timestamp), ...]}
        self.track_history: dict[int, list[tuple[float, float, float]]] = {}
        self.history_frames_count = 25  # 最大保存历史帧数
        self.movement_threshold = 5.0  # 平均移动距离阈值，小于此值认为静止
        self.min_movement_distance = 25.0  # 总移动距离阈值，超过此值认为有移动
        
        # 记录静止物体  {track_id: {'is_static': bool, 'last_check_time': timestamp}}
        self.static_objects: dict[int, dict[str, Any]] = {}
        # 记录真实人员对象的track_id（检测区内）
        self.real_person_objects: dict[int, set[int]] = {}  # {area_code: set(track_id, track_id, ...)}
        self.device_result_map_lock = threading.Lock()
        self.min_have_person_consecutive_frames_thresholds = 3 #连续三帧检测到人


    @abstractmethod
    def get_detect_area(self, device_id: int, kwargs: Optional[dict] = None) -> dict[int, np.ndarray]:
        """
        获取检测区域，返回一个字典，格式为{area_code: np.ndarray}
        :param device_id: 设备ID
        :type device_id: int
        :param kwargs: 可选参数，某些服务可能需要额外参数来确定检测区域
        :type kwargs: dict, optional
        :return: 检测区域字典
        :rtype: dict[int, np.ndarray]
        """
        raise NotImplementedError()

    @abstractmethod
    def get_filter_border_areas(self, device_id: int, kwargs: Optional[dict] = None) -> dict[int, np.ndarray]:
        """
        获取检测区域，返回一个字典，格式为{area_code: np.ndarray}
        :param device_id: 设备ID
        :type device_id: int
        :param kwargs: 可选参数，某些服务可能需要额外参数来确定检测区域
        :type kwargs: dict, optional
        :return: confidence和边界配置border_areas
        :rtype: dict[int, np.ndarray]
        """
        raise NotImplementedError()

    @abstractmethod
    def get_filter_height(self, device_id: int, kwargs: Optional[dict] = None) -> dict[int, np.ndarray]:
        """
        获取检测区域，返回一个字典，格式为{area_code: np.ndarray}
        :param device_id: 设备ID
        :type device_id: int
        :param kwargs: 可选参数，某些服务可能需要额外参数来确定检测区域
        :type kwargs: dict, optional
        :return: 边界过滤高度
        :rtype: dict[int, np.ndarray]
        """
        raise NotImplementedError()


    def clear_cache(self):
        """清理缓存的检测结果和跟踪历史，通常在服务重置或关闭时调用"""
        self.device_result_map.clear()
        self.track_history.clear()
        self.static_objects.clear()
        self.real_person_objects.clear()
    
    def camera_process(self, result: OnnxDetectionResult, kwargs: Optional[dict] = None) -> dict[int, CameraPersonResult]:
        frame_id: FixedFrameId = result.frame_id
        device_id: int = result.device_id
        detect_result_dict: dict[int, CameraPersonResult] = {}

        confidence_border_areas = self.get_filter_border_areas(device_id, kwargs)
        confidence_filter_height = self.get_filter_height(device_id, kwargs)

        for area_code, detect_area in self.get_detect_area(device_id, kwargs).items():
            area_has_person: bool = False
            confidence: float = 0.0
            object_type: str = ""
            track_ids: list[int] = []
            class_names: list[str] = []
            scores: list[float] = []
            bboxes: list[tuple[int, int, int, int]] = []
            has_persons: list[bool] = []
            move_distances: list[float] = []

            for track_id, class_name, score, (x1,y1,x2,y2) in zip(result.track_ids, result.class_names, result.scores, result.bboxes):
                xo, yo = (x1 + x2) / 2, (y1 + y2) / 2
                current_pos = (xo, yo)
                has_person: bool = False
                if class_name == 'person':
                    is_static = True  # 是否静止
                    avg_movement, total_distance = 0.0, 0.0

                    #增加俯视平视视角检测
                    BorderAreasHasPerson: bool = True
                    if len(confidence_filter_height) != 0:
                        hoist_height: float = 0.0
                        if kwargs is not None:
                            hoist_height = kwargs.get("hoist_height", 0)
                        for height_confidence, filter_height in confidence_filter_height.items():
                            if score <= height_confidence:
                                for heights in filter_height:
                                    if hoist_height < heights:
                                        self.logger.warning(f"hoist_height: {hoist_height}, score: {score}")
                                        BorderAreasHasPerson = False
                                        break
                            if BorderAreasHasPerson == False:
                                break

                    if len(confidence_border_areas) != 0:
                        for filter_confidence, filter_detect_area in confidence_border_areas.items():
                            if score <= filter_confidence:
                                processed_areas = [np.array(area).reshape(-1, 2) for area in filter_detect_area]
                                for border_areas in processed_areas:
                                    isInBorderAreas = cv2.pointPolygonTest(border_areas, (xo, yo), measureDist=False)
                                    if isInBorderAreas >= 0:
                                        self.logger.warning(f"score: {score}")
                                        BorderAreasHasPerson = False

                                    if BorderAreasHasPerson == False:
                                        break
                            if BorderAreasHasPerson == False:
                                break

                    if BorderAreasHasPerson == False:
                         continue

                    if self.is_spreader_node == True:
                        bbox = np.array([x1, y1, x2, y2])
                        hoist_height: float = 0.0
                        if kwargs is not None:
                            hoist_height = kwargs.get("hoist_height", 0)

                        lift_filter_height_and_area = self.check_whether_lift_height_and_area_filtered(bbox, area_code, device_id, hoist_height)
                        if lift_filter_height_and_area == True:
                            continue

                    # FIXME 使用中心点是否在多边形内的方式判断是否在检测区域内，measureDist=False表示返回-1, 0, 1分别表示点在外面、边界上、里面
                    inside = cv2.pointPolygonTest(
                        detect_area, (xo, yo), measureDist=False
                    )

                    # 从track_id判断是否是真人对象（人员移动后在检测区可能会停止）
                    is_real_person = self.is_real_person_object(area_code, track_id)

                    if inside >= 0:
                        if self.enable_tracker:
                            is_static, avg_movement, total_distance = self.is_static_object(track_id, current_pos)
                            if not is_static or is_real_person:
                                area_has_person = True
                                has_person = True
                                
                                # 取置信度最高的一个person作为结果输出
                                if score > confidence:
                                    confidence = score
                                self.add_real_person_object(area_code, track_id)
                        else:
                            area_has_person = True
                            has_person = True

                            # 取置信度最高的一个person作为结果输出
                            if score > confidence:
                                confidence = score

                            self.add_real_person_object(area_code, track_id)

                    else:
                        # 如果不在检测区域内，移除真实人员标记
                        self.remove_real_person_object(area_code, track_id)

                    if has_person:
                        self.logger.info(f"Has detected person - Track ID: {track_id}, Area Code: {area_code}, Confidence: {score:.3f}, Position: ({xo:.1f}, {yo:.1f}), Static: {is_static if self.enable_tracker else 'N/A'}, Real Person: {is_real_person}")

                    object_type = class_name
                    track_ids.append(track_id)
                    class_names.append(class_name)
                    scores.append(score)
                    bboxes.append((x1, y1, x2, y2))
                    has_persons.append(has_person)
                    move_distances.append(total_distance)
            
            person_area_result = CameraPersonResult(
                frame_id=frame_id,
                stamp_ns=result.stamp_ns,
                device_id=device_id,
                has_person=area_has_person,
                confidence=confidence,
                object_type=object_type,
                detect_area=detect_area,
                track_ids=track_ids,
                class_names=class_names,
                scores=scores,
                bboxes=bboxes,
                has_persons=has_persons,
                move_distances=move_distances
            )

            with self.device_result_map_lock:
                self._push_camera_result(device_id, area_code, person_area_result)
            detect_result_dict[area_code] = person_area_result

        return detect_result_dict

    def get_compact_area_result(self) -> dict[int, dict[int, CameraPersonResult]] | None:
        """获取所有区域内的相机检测结果的综合表示形式，返回一个字典，格式为{area_code: {device_id: CameraPersonResult}}"""
        final_result_dict = {}
        for device_id in self.device_result_map.keys():
            area_result_dict:dict[int, CameraPersonResult] = None
            with self.device_result_map_lock:
                area_result_dict = self._get_compact_device_result(device_id)
            if area_result_dict is not None:
                for area_code, area_result in area_result_dict.items():
                    if final_result_dict.get(area_code) is None:
                        final_result_dict[area_code] = {}
                    final_result_dict[area_code][device_id] = area_result
        return final_result_dict

    def get_compact_device_result(self) -> dict[int, dict[int, CameraPersonResult]] | None:
        """获取所有区域内的相机检测结果的综合表示形式，返回一个字典，格式为{device_id: {area_code: CameraPersonResult}}"""
        final_result_dict = {}
        for device_id in self.device_result_map.keys():
            area_result_dict:dict[int, CameraPersonResult] = None
            with self.device_result_map_lock:
                area_result_dict = self._get_compact_device_result(device_id)
            if area_result_dict is not None:
                final_result_dict[device_id] = area_result_dict
        return final_result_dict if final_result_dict else None

    def _get_compact_device_result(self, device_id: int) -> dict[int, CameraPersonResult] | None:
        """获取指定设备内的所有区域检测结果的综合表示形式，返回一个字典"""
        if self.device_result_map.get(device_id) is None:
            return None
        
        final_result_dict = {}

        area_result_dict = self.device_result_map[device_id]
        for area_code, camera_results in area_result_dict.items():
            # 综合窗口内的结果，取最后一个在区域内的结果作为最终结果
            #final_result = next((result for result in reversed(camera_results) if result.has_person), None)
            final_result = self.find_latest_consecutive_alarm_result(camera_results)

            if final_result is None and len(camera_results) > 0:
                final_result = camera_results.pop()  # 如果窗口内没有在区域内的结果，则取最后一个结果（可能是has_person=False的结果）
            
            final_result_dict[area_code] = final_result or CameraPersonResult(
                frame_id=FixedFrameId(),
                stamp_ns=0,
                device_id=device_id,
                has_person=False,
                confidence=0.0,
                object_type="",
                detect_area=np.array([]),
                track_ids=[],
                class_names=[],
                scores=[],
                bboxes=[],
                has_persons=[],
                move_distances=[]
            )
        
        return final_result_dict
    
    def find_latest_consecutive_alarm_result(self, camera_results: deque[CameraPersonResult]) -> Optional[CameraPersonResult]:
        if camera_results is None:
            return None
        
        consecutive_have_person_nums:int = 0
        have_person_index:int = 0
        for idx, res in enumerate(reversed(camera_results)):
            if res.has_person == True:
                consecutive_have_person_nums +=1
            if consecutive_have_person_nums >= self.min_have_person_consecutive_frames_thresholds:
                have_person_index = idx
                break
        
        if have_person_index == 0:
            return None
        
        return camera_results[have_person_index]

    def _push_camera_result(self, device_id: int, area_code: int, camera_result:CameraPersonResult):
        if self.device_result_map.get(device_id) is None:
            self.device_result_map[device_id] = {}

        if self.device_result_map[device_id].get(area_code) is None:
            self.device_result_map[device_id][area_code] = deque(maxlen=self.window_size)

        self.device_result_map[device_id][area_code].append(camera_result)

    def is_static_object(self, track_id, current_pos):
        """
        基于历史帧判断物体是否静止，同时更新static_objects中对象的静止状态
        Args:
            track_id: 跟踪ID
            current_pos: 当前位置 (x, y)
        Returns:
            bool: True表示静止，False表示移动
        """
        current_time = time.time()

        # 初始化跟踪历史
        if track_id not in self.track_history:
            self.track_history[track_id] = []
            self.static_objects[track_id] = {
                "is_static": False,  # 初始状态设为False，但不会立即返回
                "last_check_time": current_time,
            }
            # 不立即返回，继续执行后续逻辑

        # 添加当前位置到历史记录
        self.track_history[track_id].append(
            (current_pos[0], current_pos[1], current_time)
        )

        # 保持历史记录不超过指定帧数
        if len(self.track_history[track_id]) > self.history_frames_count:
            self.track_history[track_id].pop(0)

        # 分析历史帧中的移动情况
        history_positions = self.track_history[track_id]

        # 计算总移动距离
        total_movement = 0.0
        for i in range(1, len(history_positions)):
            prev_pos = history_positions[i - 1]
            curr_pos = history_positions[i]
            distance = math.sqrt(
                (curr_pos[0] - prev_pos[0]) ** 2 + (curr_pos[1] - prev_pos[1]) ** 2
            )
            total_movement += distance

        # 计算平均移动距离
        avg_movement = (
            total_movement / (len(history_positions) - 1)
            if len(history_positions) > 1
            else 0.0
        )

        # 计算从第一帧到最后一帧的总距离
        first_pos = history_positions[0]
        last_pos = history_positions[-1]
        total_distance = math.sqrt(
            (last_pos[0] - first_pos[0]) ** 2 + (last_pos[1] - first_pos[1]) ** 2
        )

        # 判断是否静止：
        # 1. 平均移动距离小于阈值
        # 2. 总距离小于最小移动距离阈值
        is_static = (
            avg_movement < self.movement_threshold
            and total_distance < self.min_movement_distance
        )

        # 更新静止状态
        self.static_objects[track_id]["is_static"] = is_static
        self.static_objects[track_id]["last_check_time"] = current_time
        return is_static, avg_movement, total_distance
    
    def add_real_person_object(self, area_code, track_id):
        """
        标记物体为真实人员对象
        Args:
            track_id: 跟踪ID
        """

        if area_code not in self.real_person_objects:
            self.real_person_objects[area_code] = set()

        self.real_person_objects[area_code].add(track_id)

    def remove_real_person_object(self, area_code, track_id):
        """
        移除物体的真实人员标记
        Args:
            track_id: 跟踪ID
        """

        if area_code not in self.real_person_objects:
            self.real_person_objects[area_code] = set()

        if track_id in self.real_person_objects[area_code]:
            self.real_person_objects[area_code].remove(track_id)

    def is_real_person_object(self, area_code, track_id):
        """
        判断物体是否为真实人员对象
        Args:
            track_id: 跟踪ID
        Returns:
            bool: True表示移动，False表示静止
        """

        if area_code not in self.real_person_objects:
            return False

        if track_id in self.real_person_objects[area_code]:
            return True
        else:
            return False
   
   #根据高度和面积，判断是否应该过滤    
    def check_whether_lift_height_and_area_filtered(self, bbox: np.ndarray, area_code: int, device_id:int, height: float = 0.0):
        x1, y1, x2, y2 = bbox

        w = max(0, int(round(x2 - x1)))
        h = max(0, int(round(y2 - y1)))
        bbox_area = w * h

        hoist_height: float = height
        lift_height_area = self.algl_config.LIFT_HEIGHT_AREA
        lift_height_area_device_id = self.algl_config.LIFT_HEIGHT_AREA_DEVICE_ID
        lift_filter_height_and_area: bool = False
        if device_id not in lift_height_area_device_id:
            self.logger.warning(f"the device_id:{device_id} not int lift_height_area_device_id:{lift_height_area_device_id}")
            return lift_filter_height_and_area

        for height_area in lift_height_area.values():
            max_height = height_area['max_height']
            min_height = height_area['min_height']
            max_area, min_area = height_area['filter_area']

            if hoist_height <= max_height and hoist_height >= min_height:
                if bbox_area > max_area or bbox_area < min_area:
                    self.logger.warning(f"area_code {area_code} hoist_height:{hoist_height} bbox_area:{bbox_area} be filtered")
                    lift_filter_height_and_area = True
                    break

        return lift_filter_height_and_area