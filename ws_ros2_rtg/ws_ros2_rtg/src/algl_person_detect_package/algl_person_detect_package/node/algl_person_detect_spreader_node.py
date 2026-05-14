from ast import For
from multiprocessing import Queue
import os
from re import T
import re
import time
from datetime import datetime
from typing import Any, Optional
import cv2
from exceptiongroup import catch
import numpy as np
from regex import cache_all
from shapely import area
from sympy import det, per
from algl_person_detect_package.data import (
    DetectWorkerContext,
    PersonDetectInputData,
    PersonDetectOutputData,
)
from algl_person_detect_package.decorator.camera_frame_emulator import (
    CameraFrameEmulator,
)
import rclpy
from rtg_common_package.base.camera_base import FrameStruct
from rtg_common_package.base.sub_node_base import (
    AlgorithmServiceNodeBase,
)
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_algorithm_interfaces.msg import SafetyDetectMsg, SafetyResObj, ImageData
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum

from algorithms_package.algl_utils.config_util import get_algl_config
from algorithms_package.configs.algl_config_base import AlglPersonDetectConfig
from cv_bridge import CvBridge

from rtg_common_package import plc_utils
from sensor_device_interfaces.msg._camera_msg import CameraMsg
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Header

from loguru import logger
from loguru._logger import Logger as _Logger

import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from typing import Any

# 获取配置
ALGL_CONFIG: AlglPersonDetectConfig = get_algl_config()

class PersonDetectSpreaderNode(AlgorithmServiceNodeWithExceptionReporter[AlglPersonDetectConfig]):
    def __init__(self, worker_contexts: list[DetectWorkerContext]):
        self.worker_contexts = worker_contexts
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        device_list = self.alg_dao.get_by_id(11)
        super().__init__(device_list)

        self.logger: _Logger = logger  # type: ignore
        self.logger.add(
            sink=ALGL_CONFIG.LOG_SINK,
            format=ALGL_CONFIG.LOG_FORMAT,
            rotation="00:00",
            retention=ALGL_CONFIG.LOG_RETENTION,
            level=ALGL_CONFIG.LOG_LEVEL,
            enqueue=True,  # 启用队列，避免多进程写入冲突
            serialize=False,  # 不序列化，保持可读性
            backtrace=True,  # 启用错误回溯
            diagnose=True,  # 启用诊断信息
        )

        # 创建异常消息发布器，用于节点退出时直接发送异常
        from rclpy.publisher import Publisher
        from rtg_algorithm_interfaces.msg import RtgExceptionMsg
        from rclpy.qos import qos_profile_sensor_data

        # 从配置获取相机信息
        self.gantry_camera_info = ALGL_CONFIG.GANTRY_CAMERA_INFO
        self.spreader_camera_info = ALGL_CONFIG.SPREADER_CAMERA_INFO
        # self.overhead_cameras = ALGL_CONFIG.OVERHEAD_CAMERAS
        # self.invasion_config = ALGL_CONFIG.INVASION_CONFIG
        # self.draw_config = ALGL_CONFIG.DRAW_CONFIG

        # 人员检测状态
        self.has_person = False  # 当前是否检测到人员(只要有一个相机检测到人员即为True)
        self.last_person_detection_time = 0.0  # 上次检测到人员的时间戳
        self.no_person_threshold = 3.0  # 多久没有检测到人员后，认为无人（秒）

        # 图像保存配置
        self.save_root = "/data/rtg_pic"  # 图像保存根目录
        self.enable_person_image_save = True  # 是否保存检测到人员的图像
        self.camera_image_cache = {}  # 按摄像头存储最后检测到人的图像

        self.person_detect_publisher: Publisher = self.create_publisher(
            msg_type=SafetyDetectMsg,
            topic="/algl/SafetyDetectMsg",
            qos_profile=qos_profile_sensor_data,
        )

        self.timer = self.create_timer(
            timer_period_sec=0.1,  # 降低频率，减少系统负载
            callback=self._timer_callback,
        )

        # plc信息，在plc回调中更新
        self.plc_info: Any = None

    def _timer_callback(self):
        try:
            # 从各个Worker上下文收集检测结果
            detect_data_list = []
            for worker_context in self.worker_contexts:
                try:
                    detect_data = worker_context.output_queue.get_nowait()

                    # TODO 可能会添加一些参数过滤逻辑
                    detect_data_list.append(detect_data)
                except:
                    continue

            if len(detect_data_list) == 0:
                return

            # 检测变量
            area_code = detect_data_list[0].area_code
            confidence = 0.0
            cam_code_lst = []
            save_image_list = []

            # 过滤出检测到人员的数据
            person_detect_data_list = [
                data for data in detect_data_list if data.has_person
            ]

            if len(person_detect_data_list) > 0:
                # 检测到人员
                self.has_person = True
                self.last_person_detection_time = max(
                    person_detect_data_list, key=lambda x: x.capture_time
                ).capture_time

                save_image_list = self.save_person_enter_image(
                    detect_data_list=person_detect_data_list,
                )

                confidence = max(
                    person_detect_data_list, key=lambda x: x.confidence
                ).confidence
                cam_code_lst = [data.camera_id for data in person_detect_data_list]
            else:
                # 检查无人状态持续时间
                current_time = time.time()
                if (
                    self.has_person
                    and (current_time - self.last_person_detection_time)
                    > self.no_person_threshold
                ):
                    self.has_person = False
                    save_image_list = self.save_person_leave_image(
                        detect_data_list=detect_data_list,
                    )

            self.logger.debug("开始发送检测结果") 
            # 发送检测结果消息
            self.send_detect_message(
                area_code=area_code,
                confidence=confidence,
                cam_code_lst=cam_code_lst,
                has_person=self.has_person,
                save_image_list=save_image_list,
            )
        except Exception as e:
            self.logger.error(f"定时器回调处理失败: {e}")
            pass
        finally:
            # TODO 资源释放
            pass

    def send_detect_message(
        self,
        area_code,
        confidence,
        cam_code_lst,
        has_person: bool,
        save_image_list: list,
    ):
        """发送检测结果消息"""
        # 构建消息
        msg_start = time.time()
        info_msg = SafetyResObj()
        info_msg.confidence = confidence
        info_msg.in_zone1 = False
        info_msg.in_zone2 = False
        info_msg.object_type = "person"
        info_msg.position_x = 0.0
        info_msg.position_y = 0.0

        msg = SafetyDetectMsg()
        msg.area_code = area_code
        msg.cam_code_list = cam_code_lst
        msg.has_object = has_person  # 只要有人员即为有物体
        msg.has_person = has_person

        msg.object_distance = 9999.0
        msg.object_list = [info_msg]

        # 添加图像数据
        msg.images = []
        for img_info in save_image_list:
            img_data = ImageData()
            img_data.image = img_info["image"]
            img_data.datetime = img_info["datetime"]
            msg.images.append(img_data)

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = "person_detect_spreader_frame"
        msg.header = msg_header

        # 发布消息
        self.person_detect_publisher.publish(msg)

    def save_person_enter_image(self, detect_data_list: list[PersonDetectOutputData]):
        """保存检测到人员离开的图像，并返回相对路径和时间戳"""
        save_image_list = []
        # 保存图片逻辑
        for data in detect_data_list:
            if self.enable_person_image_save and data.processed_img is not None:
                try:
                    current_timestamp = int(time.time() * 1000)
                    relative_path, _ = self._save_image_to_local(
                        img=data.processed_img,
                        camera_id=data.camera_id,
                        area_code=data.area_code,
                        enter_timestamp=current_timestamp,
                        is_enter_image=True,
                    )
                    save_image_list.append(
                        {
                            "image": relative_path,
                            "datetime": int(data.capture_time * 1000),
                        }
                    )
                except Exception as e:
                    self.logger.error(f"保存进入图像失败: {e}")

        return save_image_list

    def save_person_leave_image(self, detect_data_list: list[PersonDetectOutputData]):
        """保存检测到人员离开的图像，并返回相对路径和时间戳"""
        save_image_list = []
        for data in detect_data_list:
            if self.enable_person_image_save and data.processed_img is not None:
                try:
                    cache_img = self.camera_image_cache.get(data.camera_id, None)
                    if cache_img is not None:
                        current_timestamp = int(time.time() * 1000)
                        relative_path, _ = self._save_image_to_local(
                            img=cache_img,
                            camera_id=data.camera_id,
                            area_code=data.area_code,
                            enter_timestamp=current_timestamp,
                            is_enter_image=False,
                        )

                        save_image_list.append(
                            {"image": relative_path, "datetime": current_timestamp}
                        )
                except Exception as e:
                    self.logger.error(f"保存离开图像失败: {e}")

        return save_image_list

    def _save_image_to_local(
        self, img, camera_id, area_code, enter_timestamp, is_enter_image=False
    ):
        """
        保存检测到人员的图像到本地
        新的目录结构: /data/rtg_pic/DATE/algl_person_detect_package/CAMERAID/
        Args:
            img: 处理后的图像
            camera_id: 相机ID
            area_code: 区域代码
            enter_timestamp: 进入事件的时间戳（进入图和离开图都使用这个时间戳）
            is_enter_image: 是否为进入图像（True=进入图，False=离开图）
        Returns:
            relative_path: 相对路径
            timestamp: 时间戳
        """
        # 获取当前日期作为目录名
        current_date = datetime.now().strftime("%Y-%m-%d")

        # 创建保存目录
        save_dir = (
            f"{self.save_root}/{current_date}/algl_person_detect_package/{camera_id}"
        )
        os.makedirs(save_dir, exist_ok=True)

        # 将时间戳转换为可读的时间格式（精确到秒）
        enter_datetime = datetime.fromtimestamp(enter_timestamp / 1000)
        time_str = enter_datetime.strftime("%Y%m%d_%H%M%S")

        # 根据图像类型选择文件名
        if is_enter_image:
            # 进入图像：使用可读时间格式命名
            img_path = os.path.join(save_dir, f"{time_str}.jpg")
        else:
            # 离开图像：使用可读时间格式命名
            img_path = os.path.join(save_dir, f"{time_str}_leave.jpg")

        cv2.imwrite(img_path, img)

        # 计算相对路径
        relative_path = img_path.replace(self.save_root, "")

        image_type = "进入" if is_enter_image else "离开"
        self.logger.info(f"保存人员检测{image_type}图像: {relative_path}")
        return relative_path, enter_timestamp

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            if frame is None:
                self.logger.debug(f"相机{camera_id}未获取到图像帧，跳过处理")
                return

            # 安全高度检查
            # if hasattr(self, "plc_info") and self.plc_info is not None:
            #     current_height = self.plc_info.hoist_height
            #     if current_height >= 16.0:
            #         return

            worker_context = self.get_worker_context(str(camera_id))

            if worker_context is None:
                self.logger.debug(f"未找到相机{camera_id}对应的Worker上下文,跳过处理")
                return

            # 获取相机信息
            try:
                area_code, detect_area = self.get_camera_info(str(camera_id))
            except ValueError as e:
                self.logger.error(f"获取相机{camera_id}配置信息失败: {e}")
                return  # 跳过处理

            # 检查区域代码是否有效
            if area_code == -1:
                return

            # 获取图像数据
            image_data = frame.frame
            # 使用FrameStruct自带的时间戳，如果没有则使用当前时间
            capture_time = frame.timestamp.timestamp()

            queue_data = PersonDetectInputData(
                camera_id=str(camera_id),
                image=image_data,
                area_code=area_code,
                detect_area=detect_area,
                capture_time=capture_time,  # 添加拍摄时间戳
            )

            try:
                # 追求及时性：队列容量为1，直接替换最新数据
                if worker_context.input_queue.full():
                    self.logger.debug(f"相机{camera_id}输入队列已满，尝试清空旧数据")
                    try:
                        worker_context.input_queue.get_nowait()  # 清空旧数据
                    except:
                        pass
                else:
                    worker_context.input_queue.put(queue_data, timeout=0.01)  #
                pass
            except:
                self.logger.debug(f"相机{camera_id}输入队列已满，处理异常")
                # 队列满时跳过，避免阻塞
                pass

        except Exception as e:
            self.logger.error(f"处理相机{camera_id}回调消息失败: {e}")

    def _plc_callback(self, msg: PlcMsg):
        # 处理PLC数据
        self.plc_info = plc_utils.ros_to_zmq(msg)

    def get_worker_context(self, camera_id: str) -> Optional[DetectWorkerContext]:
        """根据相机ID获取对应的Worker上下文"""
        if self.worker_contexts is not None:
            return next(
                (
                    context
                    for context in self.worker_contexts
                    if context.camera_id == camera_id
                ),
                None,
            )
        return None

        # 获取相机对应的区域编号、检测区域 - 使用配置文件

    def get_camera_info(self, camera_id: str) -> tuple[int, np.ndarray]:
        """获取相机信息，使用配置系统"""
        # 从堆场相机配置获取
        if self.spreader_camera_info and camera_id in self.spreader_camera_info:
            camera_info = self.spreader_camera_info[camera_id]
            area_code = camera_info["area_code"]
            detect_area_list = camera_info["detect_area"]
            line_points = camera_info.get("line_points", [])

            detect_area = self.get_detect_area(camera_id, detect_area_list, line_points)

            return area_code, detect_area
        else:
            raise ValueError(
                f"Camera {camera_id} not found in any camera info configuration"
            )

    def get_detect_area(
        self, camera_id: str, detect_area_list: list, line_points: list
    ) -> np.ndarray:
        """
        根据PLC信息动态计算检测区域或使用默认检测区域
        Args:
            camera_id (str): 相机ID
            detect_area_list (list): 配置的检测区域点列表
            line_points (list): 折线点列表
        Returns:
            np.ndarray: 计算后的检测区域坐标数组
        """

        # 从PLC信息中获取高度，如果没有则使用默认高度
        height = getattr(ALGL_CONFIG, "DEFAULT_HEIGHT", 20.8)
        if hasattr(self, "plc_info") and self.plc_info is not None:
            height = self.plc_info.hoist_height

        # 检查是否需要动态计算检测区域
        if not detect_area_list or len(detect_area_list) == 0:
            if not line_points:
                raise ValueError(
                    f"Camera {camera_id} missing line points for dynamic area calculation"
                )
            detect_area_list = self._get_spreader_detect_area(
                camera_id, line_points, height
            )
        else:
            # 默认检测区域
            detect_area_list = [0, 0, 1920, 0, 1920, 1080, 0, 1080]

        detect_area = np.array(detect_area_list, dtype=np.int32).reshape(-1, 2)
        return detect_area

    def _get_spreader_detect_area(self, camera_id, line_points, h) -> list:
        """根据高度动态计算吊具检测区域
         Args:
            camera_id (str): 相机ID
            line_points (list): 折线点列表
            h (float): 吊具高度
        Returns:
            list: 计算后的检测区域坐标列表
        """
        if h < 3:
            detect_area = [0, 0, 1920, 0, 1920, 1080, 0, 1080]
            return detect_area

        x = 960
        y1 = 200
        y2 = 800

        # 从配置文件获取高度计算参数
        if (
            hasattr(ALGL_CONFIG, "HEIGHT_CALCULATION_PARAMS")
            and ALGL_CONFIG.HEIGHT_CALCULATION_PARAMS is not None
            and camera_id in ALGL_CONFIG.HEIGHT_CALCULATION_PARAMS
        ):

            params = ALGL_CONFIG.HEIGHT_CALCULATION_PARAMS[camera_id]
            x_coeffs = params["x_coeffs"]  # [a, b, c] for x = a*h^2 + b*h + c
            y1_coeffs = params["y1_coeffs"]  # [a, b, c] for y1 = a*h^2 + b*h + c
            y2_coeffs = params["y2_coeffs"]  # [a, b, c] for y2 = a*h^2 + b*h + c

            # 计算坐标
            x = x_coeffs[0] * (h**2) + x_coeffs[1] * h + x_coeffs[2]
            y1 = y1_coeffs[0] * (h**2) + y1_coeffs[1] * h + y1_coeffs[2]
            y2 = y2_coeffs[0] * (h**2) + y2_coeffs[1] * h + y2_coeffs[2]
        else:
            self.logger.warning(
                f"Camera {camera_id} missing height calculation parameters, using default values."
            )

        # 限制坐标范围
        x = min(max(0, x), 1920)
        y1 = min(max(0, y1), 1080)
        y2 = min(max(0, y2), 1080)

        # 计算检测区域
        polyline_points = list(zip(line_points[::2], line_points[1::2]))
        diaoju_x1 = self._get_line_point_x(polyline_points, y1)
        diaoju_x2 = self._get_line_point_x(polyline_points, y2)
        detect_area = [x, y1, diaoju_x1, y1]

        for point in polyline_points:
            if y1 < point[1] < y2:
                detect_area.extend(list(point))

        # detect_area.extend(line_points[2:8])
        detect_area.extend([diaoju_x2, y2, x, y2])
        detect_area = list(map(int, detect_area))
        return detect_area

    def _get_line_point_x(self, polyline_points, y):
        """
        根据给定的y坐标, 在折线上找到对应的x坐标
        Args:
            polyline_points: 折线上的点列表，格式为[(x0, y0), (x1, y1), ...]
            y: 要查询的y坐标
        Returns:
            int: 对应的x坐标，如果未找到则返回-1
        """
        x = -1
        n = len(polyline_points)
        for i in range(n - 1):
            x0, y0 = polyline_points[i]
            x1, y1 = polyline_points[i + 1]
            y_min = min(y0, y1)
            y_max = max(y0, y1)
            if y_min <= y <= y_max:
                # 使用线性插值计算x坐标
                x = x0 + (x1 - x0) * (y - y0) / (y1 - y0)
        return int(x)

    def destroy_node(self):
        """节点销毁时清理资源"""
        self.camera_image_cache.clear()
        super().destroy_node()

    def _camera_callback(self, msg: CameraMsg):
        raise NotImplementedError

    def _lidar_callback(self, msg: PointCloud2, lidar_id: int):
        raise NotImplementedError

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        raise NotImplementedError

    def _rtk_callback(self, msg: RtkMsg):
        raise NotImplementedError
