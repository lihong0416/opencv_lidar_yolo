from dataclasses import dataclass
from email.mime import image
import time
import traceback
import os
from turtle import st
from typing import Any
from datetime import datetime
from regex import F, P
from sympy import im
from cv_bridge import CvBridge
import numpy as np
import cv2
import sys
import math
from multiprocessing import Queue, Process
import rclpy
from loguru import logger
from loguru._logger import Logger as _Logger
from rclpy.qos import qos_profile_sensor_data
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from algorithms_package.algorithms.sort.sort import Sort
# from algorithms_package.algorithms.yolov8.predictor.det_predictor import YOLOv8Det
from algorithms_package.algorithms.yolov8.predictor.cls_predictor import YOLOv8Classify
from algorithms_package.algorithms.yolov8.predictor.det_predictor_track import YOLOv8Track
from algorithms_package.configs import (
    config_det_person_highview_v8,
    config_cls_person_v8,
)
from algl_person_detect_package.data import (
    DetectWorkerContext,
    PersonDetectInputData,
    PersonDetectOutputData,
    DetectBox,
)


class PersonDetectWorker(Process):
    """
    人员检测进程，每个进程处理一个摄像头的数据
    """

    def __init__(
        self,
        context: DetectWorkerContext,
    ):
        super().__init__(daemon=True)

        self.input_queue: Queue = context.input_queue
        self.output_queue: Queue = context.output_queue
        self.worker_id: int = context.worker_id
        self.camera_id: str = context.camera_id

        self.cv_br: CvBridge = CvBridge()
        # SORT跟踪器
        self.sort_tracker: Sort = Sort(max_age=30, min_hits=3, iou_threshold=0.3)

        # 在进程内直接加载检测模型 - 使用标准的YOLOv8Det加载方式
        self.detector_model: Any = None
        # 在进程内直接加载分类模型 - 使用标准的YOLOv8Det加载方式
        self.cls_model: Any = None

        # 存储跟踪对象的历史位置 - 存储中心点坐标和时间戳
        # {track_id: [(x, y, timestamp), (x, y, timestamp), ...]}
        self.track_history = {}
        self.history_frames_count = 25  # 最大保存历史帧数
        self.movement_threshold = 5.0  # 平均移动距离阈值，小于此值认为静止
        self.min_movement_distance = 15.0  # 总移动距离阈值，超过此值认为有移动
        # 记录静止物体 - 不需要手动清理，SORT跟踪器会自动管理track_id的生命周期
        # {track_id: {'is_static': bool, 'last_check_time': timestamp}}
        self.static_objects = {}

        # 静止检测开关 - 可以通过环境变量或配置文件控制
        self.enable_static_detection = True  # 是否启用静止检测

        self.debug_save_dir = "/home/dnt/ws_ros2_rtg/debug_img_save/person_detect_spreader"
        self.enable_debug_save = True  # 是否启用Debug图片保存

    def run(self):
        """
        启动进程，模型加载延迟到此方法
        """
        sleep_seconds = 0.01
        # 加载检测模型
        # self.detector_model = YOLOv8Det.from_config(config_det_person_highview_v8)
        self.detector_model = YOLOv8Track.from_config(config_det_person_highview_v8)
        # 加载分类模型
        # self.cls_model = YOLOv8Det.from_config(config_cls_person_v8)
        self.cls_model = YOLOv8Classify.from_config(config_cls_person_v8)

        while True:
            try:
                try:
                    item = self.input_queue.get(timeout=sleep_seconds)
                except:
                    continue

                detect_data = self.detector_model.infer(item.image)  # type: ignore

                compute_result: Any = self._obj_process(item, detect_data)
                # 无论是否检测到目标，都要进行后处理以保存调试图像
                if len(detect_data) > 0 and detect_data[0].boxes is not None:
                    # 有检测结果，进行正常处理
                    pass
                else:
                    pass
                    # 没有检测结果，也要进行后处理以保存图像（传入空列表）

                # 追求及时性：队列容量为1，直接替换最新数据
                if self.output_queue.qsize() > 0:
                    try:
                        self.output_queue.get_nowait()  # 清空旧数据
                    except Exception as e:
                        break

                self.output_queue.put(compute_result, timeout=sleep_seconds)
            except Exception as e:
                print("图片处理异常" + str(e))
                pass
            finally:
                time.sleep(sleep_seconds)
                continue

    def _obj_process(
        self, input_data: PersonDetectInputData, detect_data
    ) -> PersonDetectOutputData:
        """
        目标后处理函数
        """
        max_score = 0.0
        image = input_data.image
        detect_area = input_data.detect_area
        # detect_area = np.array([[0, 0],
        #                        [1920, 0],
        #                        [1920, 1080],
        #                        [0, 1080]])
        # detect_area = np.array([[600, 150],
        #                        [1300, 150],
        #                        [1300, 850],
        #                        [600, 850]])
        detect_boxes = self.get_detect_boxes(detect_data)
        # 存储真实人员信息列表模型识别到的不一定是真人，开启静态检测后追踪移动人员才是真
        real_persons = []
        print('_obj_process')
        print(detect_boxes)

        for detect_box in detect_boxes:
            track_id = detect_box.track_id
            x1, y1, x2, y2 = map(int, detect_box.box)

            # 优化：只对检测到的区域进行分类，提高分类置信度阈值
            crop_img = image[y1:y2, x1:x2]

            has_person, decls_label, class_name, cls_score = self.get_person_in_image(
                crop_img
            )

            if has_person:
                # 计算检测框中心点
                xo = int((x1 + x2) / 2)
                yo = int((y1 + y2) / 2)
                current_pos = (xo, yo)

                is_internal: bool = False
                is_static: bool = True

                # 判断是否在检测区域内, measureDist 是否计算点到多边形最近边界的带符号距离
                dist = cv2.pointPolygonTest(
                    detect_area, (xo, yo), measureDist=True
                )
                print(f'---dist---: {dist}')
                if dist >= 0:
                    # 在检测区域内，检查是否静止（如果启用静止检测）
                    if self.enable_static_detection:
                        is_static = self.is_static_object(track_id, current_pos)

                        if not is_static:
                            print(f'---is_static---: {is_static}')
                            # 不是静止物体，正常处理并上报
                            is_internal = True
                            real_persons.append(
                                (class_name, cls_score, (x1, y1, x2, y2))
                            )
                            if cls_score > max_score:
                                max_score = cls_score
                            # 移除移动人员日志
                    else:
                        # 未启用静止检测，正常处理所有检测到的人员
                        is_internal = True
                        real_persons.append((class_name, cls_score, (x1, y1, x2, y2)))
                        if cls_score > max_score:
                            max_score = cls_score
                else:
                    is_internal = False
                    # 在检测区域外，清理相关数据（因为物体已经离开检测区域）
                    if track_id in self.track_history:
                        del self.track_history[track_id]
                    if track_id in self.static_objects:
                        del self.static_objects[track_id]
                
                # self.draw_person_detect_box(
                #     image, detect_box, track_id, class_name, cls_score, is_internal
                # )

                self.draw_person_detect_box_2(
                    image, detect_box, track_id, class_name, cls_score, is_internal
                )
                # 保存筛选逻辑前的检测结果
                if self.enable_debug_save:   
                    self.save_det_cls_res(image, self.camera_id)
        
        # if self.enable_debug_save:
        #     class_id = detect_box.class_id
        #     self.draw_det_cls_res(image, detect_box, track_id, class_name, cls_score, self.camera_id)
        print(f'real_persons: {real_persons}')

        if detect_area is not None:
            self.draw_person_detect_area(
                self.camera_id, image, detect_area, len(real_persons) > 0
            )
        if len(real_persons) > 0:   # 当最终结果判定检测到区域内移动的人时，保存结果图片
            # 保存Debug图片，一般用作调试时使用
            if self.enable_debug_save:
                self._save_debug_image(
                    image,
                    self.camera_id
                )
    
        has_object = False  # 是否有物体
        has_person = False  # 是否有人
        confidence = 0.0
        processed_img = None
        flow_id = f"unknown_{int(time.time() * 1000)}"

        if len(real_persons) > 0:
            has_object = True  # 是否有物体
            has_person = True  # 是否有人
            confidence = max_score
            processed_img = image

        return PersonDetectOutputData(
            camera_id=input_data.camera_id,
            area_code=input_data.area_code,
            has_object=has_object,
            has_person=has_person,
            confidence=confidence,
            capture_time=time.time(),
            processed_img=processed_img, 
            flow_id=flow_id,
        )

    def get_detect_boxes(self, detect_data) -> list[DetectBox]:
        """
        提取检测框信息
        处理跟踪ID可能为None的情况
        处理后返回DetectBox列表
        """
        detect_boxes = []
        if detect_data[0].boxes is not None and detect_data[0].boxes.id is not None:
            boxes = detect_data[0].boxes.xyxy.cpu().numpy()
            track_ids = detect_data[0].boxes.id.cpu().numpy().astype(int)
            class_ids = detect_data[0].boxes.cls.cpu().numpy().astype(int)
            confidences = detect_data[0].boxes.conf.cpu().numpy()
            # 如果没有跟踪ID，生成临时ID
            # track_ids = np.arange(len(boxes))
            for args in zip(boxes, track_ids, class_ids, confidences):
                detect_boxes.append(DetectBox(*args))

        return detect_boxes

    def get_person_in_image(self, image) -> tuple[bool, int, str, float]:
        """
        调用分类模型检测图片中是否包含人员,
        返回是否包含人员，分类标签，分类名称，分类置信度
        仅关注人员类别，其他类别均视为非人员
        """
        # 使用YOLOv8Det分类方式
        cls_results = self.cls_model.infer(image)
        # 提取最高置信度的类别分数及其对应的标签
        cls_score, cls_label = cls_results[0].probs.top1conf.cpu().numpy().tolist(), cls_results[0].probs.top1
        # class_name = self.cls_model._model.names[cls_label]

        # 只关注人员检测：cls_label == 1 表示 person
        if cls_label == 1:
            class_name = "person"
        else:
            class_name = "non_person"

        return (cls_label == 1, cls_label, class_name, cls_score)
    
    def draw_det_cls_res(self, image, detect_box, track_id, class_name, cls_score, camera_id):
        color_list = [(0,0,255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]
        track_id = detect_box.track_id
        x1, y1, x2, y2 = map(int, detect_box.box)
        class_id = detect_box.class_id
        conf = detect_box.confidence
        det_content = self.detector_model.names[class_id] + ': ' + f'{conf:.3f}' + ': ' + str(track_id)
        cls_content = class_name + ': ' + f'{cls_score:.3f}'
        color = color_list[class_id]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=2)
        cv2.putText(image, det_content, (x1, y1-30), cv2.FONT_HERSHEY_COMPLEX, 0.7, color, thickness=2)
        cv2.putText(image, cls_content, (x1, y1-5), cv2.FONT_HERSHEY_COMPLEX, 0.7, color, thickness=2)

    def save_det_cls_res(self, image, camera_id):
        # 获取当前日期作为目录名
        current_date = datetime.now().strftime("%Y-%m-%d")
        # 创建保存目录
        save_dir = (
            # f"{self.debug_save_dir}/det_cls_res/{current_date}/{camera_id}"
            f"{self.debug_save_dir}/det_cls_res"
        )
        os.makedirs(save_dir, exist_ok=True)
        # 将时间戳转换为可读的时间格式（精确到秒）
        enter_datetime = datetime.fromtimestamp(time.time())
        time_str = enter_datetime.strftime("%Y%m%d_%H%M%S")
        # img_path = os.path.join(save_dir, f"{time_str}.jpg")
        img_path = os.path.join(save_dir, f"{camera_id}_det_cls_res.jpg")
        cv2.imwrite(img_path, image)

    def draw_person_detect_box(
        self, image, detect_box, track_id, class_name, cls_score, is_internal
    ):
        """
        绘制人员检测信息
        """
        # 绘制颜色定义：
        # 红色(0,0,255) - 区域内移动物体
        # 黄色(0,255,255) - 区域外移动物体
        # 蓝色(255,0,0) - 静止物体（无论内外）
        color_list = [
            (0, 0, 255),
            (0, 255, 255),
            (255, 0, 0),
            (0, 255, 255),
            (255, 0, 255),
            (255, 255, 0),
        ]

        x1, y1, x2, y2 = map(int, detect_box.box)
        if (
            track_id in self.static_objects
            and self.static_objects[track_id]["is_static"]
        ):
            # 静止物体 - 蓝色（无论内外）
            color = color_list[2]  # 蓝色
            status_text = "STATIC"
        elif is_internal:
            # 区域内移动物体 - 红色
            color = color_list[0]  # 红色
            status_text = "MOVING_IN"
        else:
            # 区域外移动物体 - 黄色
            color = color_list[1]  # 黄色
            status_text = "OUTSIDE"

        cls_content = f"{class_name}: {cls_score:.3f}: {track_id} ({status_text})"

        # 绘制检测框和标签
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=2)
        cv2.putText(
            image,
            cls_content,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_COMPLEX,
            0.7,
            color,
            thickness=2,
        )
    
    def draw_person_detect_box_2(
        self, image, detect_box, track_id, class_name, cls_score, is_internal
    ):
        """
        绘制人员检测信息
        """
        # 绘制颜色定义：
        # 红色(0,0,255) - 区域内移动物体
        # 黄色(0,255,255) - 区域外移动物体
        # 蓝色(255,0,0) - 静止物体（无论内外）
        color_list = [
            (0, 0, 255),
            (0, 255, 255),
            (255, 0, 0),
            (0, 255, 255),
            (255, 0, 255),
            (255, 255, 0),
        ]

        x1, y1, x2, y2 = map(int, detect_box.box)
        if (
            track_id in self.static_objects
            and self.static_objects[track_id]["is_static"]
        ):
            # 静止物体 - 蓝色（无论内外）
            color = color_list[2]  # 蓝色
            status_text = "STATIC"
        elif is_internal:
            # 区域内移动物体 - 红色
            color = color_list[0]  # 红色
            status_text = "MOVING_IN"
        else:
            # 区域外移动物体 - 黄色
            color = color_list[1]  # 黄色
            status_text = "OUTSIDE"

        det_list = ['person', 'traffic_cones', 'other']
        class_id = detect_box.class_id
        conf = detect_box.confidence
        # det_content = self.detector_model.names[class_id] + ': ' + f'{conf:.3f}' + ': ' + str(track_id)
        det_content = det_list[class_id] + ': ' + f'{conf:.3f}' + ': ' + str(track_id)
        cls_content = f"{class_name}: {cls_score:.3f}: {track_id} ({status_text})"
        # 绘制检测框和标签
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=2)
        cv2.putText(image, det_content, (x1, y1-30), cv2.FONT_HERSHEY_COMPLEX, 0.7, color, thickness=2)
        cv2.putText(image, cls_content, (x1, y1 - 5), cv2.FONT_HERSHEY_COMPLEX, 0.7, color, thickness=2,)

    def draw_person_detect_area(self, camera_id, img, detect_area, has_person):
        """
        绘制检测区域边界
        绘制无人员检测标签
        """
        # 无论是否检测到人，都要绘制检测区域边界
        if detect_area is not None and len(detect_area) > 0:
            # 转换为整数坐标
            detect_area_int = np.array(detect_area, dtype=np.int32)
            cv2.polylines(img, [detect_area_int], True, (0, 255, 0), 3)

            # 绘制入侵检测区域（50-200像素的回型区域）
            self._draw_invasion_zones(img, detect_area_int, camera_id)

        # 如果没有检测到人，添加"无人员检测"的标签
        if not has_person:
            cv2.putText(
                img,
                "No Person Detected",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

    def _draw_invasion_zones(self, img, detect_area, area_code):
        """
        绘制入侵检测区域（50-200像素的回型区域）
        使用虚线绘制入侵检测的边界
        """
        try:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [detect_area], (255,))
            dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            invasion_mask = np.zeros(img.shape[:2], dtype=np.uint8)
            invasion_mask[(dist_transform >= 50) & (dist_transform <= 200)] = 255
            contours, _ = cv2.findContours(
                invasion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                self._draw_dashed_contour(
                    img, contour, (255, 0, 255), 2
                )  # Purple dashed line
            if len(contours) > 0:
                largest_contour = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest_contour) > 100:
                    M = cv2.moments(largest_contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        cv2.putText(
                            img,
                            f"Invasion Zone {area_code}",
                            (cx - 50, cy),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 0, 255),
                            2,
                        )
        except Exception as e:
            pass

    def _draw_dashed_contour(self, img, contour, color, thickness):
        """
        绘制虚线轮廓
        """
        try:
            points = contour.reshape(-1, 2)
            dash_length = 10
            gap_length = 5
            for i in range(len(points)):
                start_point = tuple(points[i])
                end_point = tuple(points[(i + 1) % len(points)])
                length = np.sqrt(
                    (end_point[0] - start_point[0]) ** 2
                    + (end_point[1] - start_point[1]) ** 2
                )
                if length > 0:
                    dx = (end_point[0] - start_point[0]) / length
                    dy = (end_point[1] - start_point[1]) / length
                    current_length = 0
                    while current_length < length:
                        segment_end_length = min(current_length + dash_length, length)
                        start_x = int(start_point[0] + current_length * dx)
                        start_y = int(start_point[1] + current_length * dy)
                        end_x = int(start_point[0] + segment_end_length * dx)
                        end_y = int(start_point[1] + segment_end_length * dy)
                        cv2.line(
                            img, (start_x, start_y), (end_x, end_y), color, thickness
                        )
                        current_length += dash_length + gap_length
        except Exception as e:
            pass

    def is_static_object(self, track_id, current_pos):
        """
        基于历史帧判断物体是否静止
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

        print(f'avg_movement: {avg_movement}')
        print(f'total_movement: {total_movement}')

        return is_static

    def _save_debug_image(
        self, img, camera_id
    ):
        """
        保存Debug图片
        Args:
            img: 处理后的图像
            camera_id: 相机ID
        Returns:
        """
        # 获取当前日期作为目录名
        current_date = datetime.now().strftime("%Y-%m-%d")

        # 创建保存目录
        save_dir = (
            # f"{self.debug_save_dir}/{current_date}/{camera_id}"
            f"{self.debug_save_dir}/final_res"
        )
        os.makedirs(save_dir, exist_ok=True)

        # 将时间戳转换为可读的时间格式（精确到秒）
        enter_datetime = datetime.fromtimestamp(time.time())
        time_str = enter_datetime.strftime("%Y%m%d_%H%M%S")
        # img_path = os.path.join(save_dir, f"{time_str}.jpg")
        img_path = os.path.join(save_dir, f"{camera_id}_final_res.jpg")

        cv2.imwrite(img_path, img)