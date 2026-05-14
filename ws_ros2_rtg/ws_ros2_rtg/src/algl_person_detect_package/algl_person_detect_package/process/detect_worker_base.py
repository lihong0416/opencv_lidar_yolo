import math
from multiprocessing import Process
import threading
import time
from typing import Any
from algl_person_detect_package.data import DetectBox
import asyncio

class DetectWorkerBase(threading.Thread):
    """"""
    def __init__(self):
        super().__init__()
        
        # 存储跟踪对象的历史位置 - 存储中心点坐标和时间戳 {track_id: [(x, y, timestamp), (x, y, timestamp), ...]}
        self.track_history = {}
        self.history_frames_count = 25  # 最大保存历史帧数
        self.movement_threshold = 5.0  # 平均移动距离阈值，小于此值认为静止
        self.min_movement_distance = 25.0  # 总移动距离阈值，超过此值认为有移动
        
        # 记录静止物体 - 不需要手动清理，SORT跟踪器会自动管理track_id的生命周期  {track_id: {'is_static': bool, 'last_check_time': timestamp}}
        self.static_objects = {}

        # 记录真实人员对象的track_id（检测区内）
        self.real_person_objects = {}  # {area_code: set(track_id, track_id, ...)}

    def get_detect_boxes(self, detector_model, image) -> list[DetectBox]:
        """
        调用检测模型，提取检测框信息
        处理后返回DetectBox列表
        """
        detect_data = detector_model.infer(image)  # type: ignore

        detect_boxes = []
        if detect_data[0].boxes is not None and detect_data[0].boxes.id is not None:
            boxes = detect_data[0].boxes.xyxy.cpu().numpy()
            track_ids = detect_data[0].boxes.id.cpu().numpy().astype(int)
            class_ids = detect_data[0].boxes.cls.cpu().numpy().astype(int)
            confidences = detect_data[0].boxes.conf.cpu().numpy()

            for (box, track_id, class_id, confidence) in zip(boxes, track_ids, class_ids, confidences):
                detect_boxes.append(DetectBox(
                    box=box,
                    track_id=track_id,
                    class_id=class_id,
                    confidence=confidence,
                ))

        return detect_boxes

    def get_person_in_image(self, cls_model, image) -> tuple[bool, int, str, float]:
        """
        调用分类模型检测图片中是否包含人员,
        返回是否包含人员，分类标签，分类名称，分类置信度
        仅关注人员类别，其他类别均视为非人员
        """
        # 使用YOLOv8Det分类方式
        cls_results = cls_model.infer(image)
        # 提取最高置信度的类别分数及其对应的标签
        cls_score, cls_label = cls_results[0].probs.top1conf.cpu().numpy().tolist(), cls_results[0].probs.top1

        # 只关注人员检测：cls_label == 1 表示 person
        if cls_label == 1:
            class_name = "person"
        else:
            class_name = "non_person"

        return (cls_label == 1, cls_label, class_name, cls_score)
    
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