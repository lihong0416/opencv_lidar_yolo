import traceback
import os
import cv2
from datetime import datetime
from algorithms_package.configs.algl_config_base import AlglGantryPositionConfig
from rtg_common_package import plc_utils
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
from algl_gantry_position_package.utils.camera_utils import get_vision_gantry_bias, get_map_gantry_pos
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg

# from algorithms_package.algorithms.ppocr.infer_rec import OCR_rec
import utm
import rclpy
from sensor_msgs.msg import PointCloud2
from rtg_algorithm_interfaces.msg import GantryPosMsg, GantryVisionTriggerMsg
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
import numpy as np
import math
from std_msgs.msg import Header
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import qos_profile_sensor_data
from algl_gantry_position_package.util import KalmanFilter, YardMap, cal_vis_info
from rtg_common_package.base.camera_base import FrameStruct
from algorithms_package.algl_utils.ImageProcess import ImageProcess
from algorithms_package.configs import config_det_lane_corner
from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector

import matplotlib

matplotlib.use("Agg")  # 无GUI后端，避免远程服务器报错
import matplotlib.pyplot as plt


class GantryPositionNode(AlgorithmServiceNodeWithExceptionReporter[AlglGantryPositionConfig]):
    def __init__(self):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(25))

        m_cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth = 1
        # self.gantry_qos_profile = QoSProfile(depth=1)
        self.gantry_pos_publisher: Publisher = self.create_publisher(
            msg_type=GantryPosMsg,
            topic="/algl/GantryPosMsg",
            qos_profile=qos_profile_sensor_data,
            callback_group=m_cb_group,
        )

        self.timer = self.create_timer(
            timer_period_sec=0.04,
            callback=self._timer_callback,
            callback_group=m_cb_group,
        )

        # 订阅视觉检测触发消息
        trigger_cb_group = MutuallyExclusiveCallbackGroup()
        self.vision_trigger_subscriber = self.create_subscription(
            msg_type=GantryVisionTriggerMsg,
            topic="/rtg/gantry_vision_trigger",
            callback=self._vision_trigger_callback,
            qos_profile=10,
            callback_group=trigger_cb_group,
        )

        self.map = YardMap(self.ALGL_CONFIG.MAP_PATH)

        self.image_process = ImageProcess()
        # self.ocr_rec = OCR_rec(ALGL_CONFIG.OCR_CONFIG)
        # self.ocr_rec.load_checkpoint()
        # self.bayid_detector = YOLOv5Detector.from_config(config_det_baynum)
        # self.lane_seg = DeeplabV3(model_path=ALGL_CONFIG.LAND_MODEL_P)

        # 加载车道角点检测器（用于视觉定位）
        try:
            self.bay_detector = YOLOv5Detector.from_config(config_det_lane_corner)
            self.logger.info("车道角点检测器加载成功")
        except Exception as e:
            self.logger.error(f"车道角点检测器加载失败: {e}")
            self.bay_detector = None

        self.obj_lst = []  # 算法识别结果

        # MC001
        self.plc_info: PlcRtgStatus | None = None

        self.seg_roi = self.ALGL_CONFIG.LAND_SEG_ROI
        # MC001
        self.plc_info: PlcRtgStatus | None = None
        self.agss1 = None
        self.agss2 = None  # 与plc中的信息单位不一致，mm->m
        self.gantry_vel = None
        self.theta_vis = 14.698419297948085

        # RTK
        self.gga_data = None
        self.rmc_data = None
        self.vtg_data = None

        # 需要给出的信息
        self.block = ""
        self.bay_no = ""
        self.bay_size = 40
        self.gantry_pos = 0.0
        self.gps_position = [0.0, 0.0]
        self.gantry_deviation = 0
        self.gantry_angle = 0.0
        self.gantry_velocity = 0.0
        self.gps_state = 0

        # 最后一次的相机图像（这里只取C22）
        self.latest_camera_id = None
        self.latest_image = None

        # 视觉定位结果缓存（由vision_trigger_callback触发更新）
        self._vision_pos_state: int = 0  # 0=未检测, 1=可用, 2=不可用
        self._vision_offset: float = 0.0

        # debug图片保存目录
        self._debug_image_dir = os.path.join(os.getcwd(), "debug_image_save", "gantry_position")
        os.makedirs(self._debug_image_dir, exist_ok=True)
        self.logger.info(f"Debug图片保存目录: {self._debug_image_dir}")
        # 初始化数据缓存列表（最大100条，满后剔除最旧数据）
        self.lon_history = []  # 存储经度历史数据
        self.lat_history = []  # 存储纬度历史数据
        self.gantry_pos_history = []  # 存储龙门架位置历史数据
        self.max_history_len = 100  # 最大缓存数量限制

        self.lon_change_threshold = 0.00000006
        self.lat_change_threshold = 0.00000006
        self.gantry_pos_threshold = 0.006
        # 2. 存储上一次的数值，用于计算变化量
        self.last_lon = None
        self.last_lat = None
        self.last_gantry_pos = None

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        # return
        # if camera_id == 38:
        # img = self.image_process.rectify_frame(frame.frame, str(camera_id))
        # cv2.imwrite("./38.jpg", img)

        if frame is None or frame.frame is None:
            return

        if camera_id == 38:
            self.latest_camera_id = camera_id
            self.latest_image = frame.frame

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        raise NotImplementedError

    def _lidar_callback(self, msg: PointCloud2, id: int):
        raise NotImplementedError

    def _plc_callback(self, msg: PlcMsg):
        self.plc_info = plc_utils.ros_to_zmq(msg)

        self.agss1 = self.plc_info.agss1 / 1000.0  # mm to m
        self.agss2 = self.plc_info.agss2 / 1000.0  # mm to m

        self.gantry_vel = 0.25 * (
            msg.gantry_velocity_1 + msg.gantry_velocity_2 + msg.gantry_velocity_3 + msg.gantry_velocity_4
        )

        # 大车有速度时，复位视觉定位状态
        # 这样下一次拿到检测结果时，可以立即执行大车动作
        if abs(self.gantry_vel) > 0.01:  # 有速度时（阈值0.001避免浮点误差）
            if self._vision_pos_state != 0:
                self.logger.debug(f"大车移动中(v={self.gantry_vel:.3f})，复位视觉定位状态")
            self._vision_pos_state = 0
            self._vision_offset = 0.0

    def _vision_trigger_callback(self, msg: GantryVisionTriggerMsg):
        """视觉检测触发回调"""
        trigger_type = msg.trigger_type
        is_verification = trigger_type == 3

        if is_verification:
            self.logger.info(f"收到视觉检测触发消息, type={trigger_type} (验证检测)")
        else:
            self.logger.info(f"收到视觉检测触发消息, type={trigger_type}")

        # 执行精定位
        self._perform_precision_alignment(is_verification=is_verification)

    def _save_debug_image(self, image, debug_info, index: int, is_verification: bool = False):
        """
        保存带有检测框等debug信息的图片

        Args:
            image: 矫正后的图像
            debug_info: 检测debug信息
            index: 图片索引（第几次检测）
            is_verification: 是否为验证检测
        """
        try:
            if image is None:
                return

            # 复制图像用于绘制
            debug_img = image.copy()

            # 绘制ROI区域
            roi_region = debug_info.get("roi_region")
            if roi_region:
                x1, y1, x2, y2 = roi_region
                cv2.rectangle(debug_img, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(debug_img, "ROI", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            # 绘制检测框
            detections = debug_info.get("detections", [])
            for det in detections:
                box = det.get("box_in_image")
                if box:
                    x1, y1, x2, y2 = box
                    score = det.get("score", 0)
                    class_name = det.get("class_name", "")
                    cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{class_name}: {score:.2f}"
                    cv2.putText(debug_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # 绘制角点
            corner_point = debug_info.get("corner_point")
            if corner_point and len(corner_point) >= 2:
                # corner_point 是 ROI 内坐标，需要加上 ROI 偏移
                if roi_region:
                    cx, cy = corner_point[0] + roi_region[0], corner_point[1] + roi_region[1]
                else:
                    cx, cy = corner_point[0], corner_point[1]
                cv2.circle(debug_img, (cx, cy), 8, (0, 0, 255), -1)
                cv2.putText(debug_img, "Corner", (cx + 10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # 绘制底部中心点
            bottom_mid = debug_info.get("bottom_mid_point")
            if bottom_mid:
                bx, by = int(bottom_mid[0]), int(bottom_mid[1])
                cv2.circle(debug_img, (bx, by), 8, (255, 0, 255), -1)
                cv2.putText(debug_img, "BottomMid", (bx + 10, by), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

            # 添加文本信息
            info_texts = []
            info_texts.append(
                f"Bay: {debug_info.get('stack_no', '')}/{debug_info.get('bay_no', '')}/{debug_info.get('bay_size', '')}"
            )
            bias_cm = debug_info.get("bias_cm")
            bias_m = debug_info.get("bias_m")
            if bias_cm is not None:
                info_texts.append(f"Bias: {bias_cm:.2f} cm ({bias_m:.4f} m)")
            else:
                info_texts.append("Bias: N/A")
            info_texts.append(f"Detection #{index + 1}")
            if is_verification:
                info_texts.append("[VERIFICATION]")

            y_offset = 30
            for text in info_texts:
                cv2.putText(debug_img, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                y_offset += 30

            # 生成文件名（可读的时间戳格式）
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # 精确到毫秒
            if is_verification:
                filename = f"{timestamp}_verify_{index+1:02d}.jpg"
            else:
                filename = f"{timestamp}_{index+1:02d}.jpg"

            filepath = os.path.join(self._debug_image_dir, filename)
            cv2.imwrite(filepath, debug_img)

        except Exception as e:
            self.logger.debug(f"保存debug图片失败: {e}")

    def _perform_precision_alignment(self, is_verification: bool = False):
        """
        执行精确定位，循环检测10次取平均值

        Args:
            is_verification: 是否为验证检测（不更新状态，只记录log和保存debug图）
        """
        log_prefix = "[验证检测] " if is_verification else ""

        try:
            # 检查模型是否加载
            if self.bay_detector is None:
                if not is_verification:
                    self._vision_pos_state = 2  # 不可用
                    self._vision_offset = 0.0
                self.logger.warning(f"{log_prefix}车道角点检测器未加载，无法执行视觉定位")
                return

            # 获取当前位置和贝位信息
            gantry_position = get_rmc_info(self.rmc_data.lat, self.rmc_data.lon, self.ALGL_CONFIG)
            _, nearest_stack_data, _ = self.map.get_nearest_stack(gantry_position)

            stack_name = str(nearest_stack_data.get("stack_name", ""))
            stack_type = str(nearest_stack_data.get("stack_type", ""))
            block_name = str(nearest_stack_data.get("block_name", ""))
            # 获取地图位置
            map_gantry_pos = get_map_gantry_pos(block_name, stack_name, stack_type)
            if map_gantry_pos is None:
                if not is_verification:
                    self._vision_pos_state = 2  # 不可用
                    self._vision_offset = 0.0
                self.logger.warning(f"{log_prefix}未找到贝位 {stack_name}/{stack_type} 的地图位置")
                return

            # 循环检测10次，收集有效的偏移值
            valid_biases = []
            for i in range(10):
                try:
                    # 使用带debug信息的版本
                    bias, debug_info = get_vision_gantry_bias(
                        self.latest_camera_id,
                        self.latest_image,
                        "Y1",
                        stack_name,
                        stack_type,
                        self.bay_detector,
                        return_debug_info=True,
                    )

                    # 保存debug图片
                    rectified_image = debug_info.get("rectified_image") if debug_info else None
                    if rectified_image is not None:
                        self._save_debug_image(rectified_image, debug_info, i, is_verification)

                    if bias is not None:
                        valid_biases.append(bias)
                except Exception as e:
                    self.logger.debug(f"{log_prefix}第{i+1}次视觉检测异常: {e}")
                    continue

            # 检查有效结果数量
            if len(valid_biases) == 0:
                if not is_verification:
                    self._vision_pos_state = 2  # 不可用
                    self._vision_offset = 0.0
                self.logger.warning(f"{log_prefix}视觉定位失败，10次检测均无有效结果，贝位: {stack_name}/{stack_type}")
                return

            # 计算平均偏移、最大偏差、最小偏差
            avg_bias = sum(valid_biases) / len(valid_biases)
            max_bias = max(valid_biases)
            min_bias = min(valid_biases)

            # 验证偏差是否在合理范围
            vision_gantry_pos = map_gantry_pos + avg_bias

            if is_verification:
                # 验证检测模式：只记录日志，不更新状态
                self.logger.info(
                    f"{log_prefix}检测完成，有效检测{len(valid_biases)}次，"
                    f"目标位置：{map_gantry_pos:.3f}，RTK位置：{gantry_position:.3f}，"
                    f"视觉位置：{vision_gantry_pos:.3f}，"
                    f"平均偏差: {avg_bias*100:.1f} cm，最大偏差: {max_bias*100:.1f} cm，最小偏差: {min_bias*100:.1f} cm"
                )
            else:
                # 正常检测模式：更新状态
                if abs(vision_gantry_pos - gantry_position) < 1.0:  # 视觉和RTK定位1m内才启用
                    self._vision_pos_state = 1  # 可用
                    self._vision_offset = float(avg_bias)
                    self.logger.info(
                        f"视觉定位成功，有效检测{len(valid_biases)}次，"
                        f"目标位置：{map_gantry_pos:.3f}，RTK位置：{gantry_position:.3f}，"
                        f"视觉位置：{vision_gantry_pos:.3f}，"
                        f"平均偏差: {avg_bias*100:.1f} cm，最大偏差: {max_bias*100:.1f} cm，最小偏差: {min_bias*100:.1f} cm"
                    )
                else:
                    self._vision_pos_state = 2  # 不可用（偏差过大）
                    self._vision_offset = 0.0
                    self.logger.warning(
                        f"视觉定位偏差过大，RTK: {gantry_position:.3f}, 视觉: {vision_gantry_pos:.3f}，"
                        f"平均偏差: {avg_bias*100:.1f} cm，最大偏差: {max_bias*100:.1f} cm，最小偏差: {min_bias*100:.1f} cm"
                    )

        except Exception as e:
            self.logger.error(f"{log_prefix}精定位执行失败: {e}")
            if not is_verification:
                self._vision_pos_state = 2  # 不可用
                self._vision_offset = 0.0

    def _sync_callback(self, *msgs):
        pass

    def _rtk_callback(self, msg: RtkMsg):
        try:
            pre_gps_state = self.gps_state
            gps_qual = msg.gga.gps_qual
            if gps_qual != 4 and gps_qual != 5:
                self.logger.warning("RTK GGA data quality now is {}, is not 4 or 5".format(msg.gga.gps_qual))

            if gps_qual == 4 or gps_qual == 5:
                self.gps_state = 1  # 正常
                if pre_gps_state != 1:
                    dev = self.exception_reporter.devices.get(msg.rtk_id)
                    self.exception_reporter.report_exception_solved(
                        code=ExceptionCodeEnum.E204,
                        detail=f"{dev.name if dev else 'RTK'} GPS quality recovered to normal ({gps_qual}).",
                    )
            else:
                if gps_qual == 0:
                    self.gps_state = 0  # 未连接
                else:
                    self.gps_state = 2  # 故障

                if pre_gps_state == 1:
                    dev = self.exception_reporter.devices.get(msg.rtk_id)
                    self.exception_reporter.report_exception(
                        code=ExceptionCodeEnum.E204,
                        detail=f"{dev.name if dev else 'RTK'} GPS quality is {gps_qual}, not normal (expected 4 or 5)",
                    )

            # TODO VI015 传感器状态判断

            self.gga_data = msg.gga
            self.rmc_data = msg.rmc
            self.vtg_data = msg.vtg
            # print(f"RTK GGA: {self.gga_data}, \nRMC: {self.rmc_data}, \nVTG: {self.vtg_data}")

            self.gps_position = [self.rmc_data.lon, self.rmc_data.lat] if self.rmc_data else [0.0, 0.0]

        except Exception as e:
            self.logger.error(f"Failed to process RTK message: {e}")

    def _laser_callback(self, msg):
        raise NotImplementedError

    def _final_process(self):
        # 检查传感器是否正常，当前是检查所有值是不是None，之后应该选择更好的处理方式 TODO
        check_sensor_ready = self.check_sensor_ready()
        if not check_sensor_ready:
            self.logger.warning("传感器未准备就绪，无法进行定位")
            return None

        position_rtk = get_rmc_info(self.rmc_data.lat, self.rmc_data.lon, self.ALGL_CONFIG)
        self.position_rtk = position_rtk

        deviation_agss = 0.9 - (self.agss1 + self.agss2) / 2
        angle_agss = math.asin((self.agss2 - self.agss1) / self.ALGL_CONFIG.AGSS_DISTANCE)

        gantry_v1 = self.plc_info.gantry_velocity_1
        gantry_v2 = self.plc_info.gantry_velocity_2
        gantry_v3 = self.plc_info.gantry_velocity_3
        gantry_v4 = self.plc_info.gantry_velocity_4
        speed_plc = (gantry_v1 + gantry_v2 + gantry_v3 + gantry_v4) / 4
        return (
            position_rtk,
            deviation_agss,
            angle_agss,
            self.rmc_data.lat,
            self.rmc_data.lon,
            self.gps_state,
            self._vision_pos_state,
            self._vision_offset,
            self.agss1,
            self.agss2,
            speed_plc,
        )

    def _timer_callback(self):
        msg = GantryPosMsg()

        result = self._final_process()  # (x,y,v_x,theta)
        if result is None:
            return

        gantry_position = result[0]
        gantry_deviation = result[1]
        gantry_angle = result[2]
        lon, lat = result[4], result[3]
        gps_state = result[5]
        vision_pos_state, vision_offset = result[6], result[7]
        agss1, agss2 = result[8], result[9]
        speed_plc = result[10]

        if speed_plc < 0.001:
            # 1. 经度变化判断
            if self.last_lon is not None:
                lon_change = abs(lon - self.last_lon)
                if lon_change > self.lon_change_threshold:
                    self.logger.warning(
                        f"经度变化超过阈值！上一次: {self.last_lon:.8f}, 当前: {lon:.8f}, 变化量: {lon_change:.8f}, 阈值: {self.lon_change_threshold:.8f}"
                    )

            # 2. 纬度变化判断
            if self.last_lat is not None:
                lat_change = abs(lat - self.last_lat)
                if lat_change > self.lat_change_threshold:
                    self.logger.warning(
                        f"纬度变化超过阈值！上一次: {self.last_lat:.8f}, 当前: {lat:.8f}, 变化量: {lat_change:.8f}, 阈值: {self.lat_change_threshold:.8f}"
                    )

            # 3. 龙门架位置变化判断
            if self.last_gantry_pos is not None:
                gantry_pos_change = abs(gantry_position - self.last_gantry_pos)
                if gantry_pos_change > self.gantry_pos_threshold:
                    self.logger.warning(
                        f"龙门架位置变化超过阈值！上一次: {self.last_gantry_pos:.3f}m, 当前: {gantry_position:.3f}m, 变化量: {gantry_pos_change:.3f}m, 阈值: {self.gantry_pos_threshold:.3f}m"
                    )

        self.last_lon = lon
        self.last_lat = lat
        self.last_gantry_pos = gantry_position
        # 新增数据到列表，超过100条则剔除最旧数据
        self.lon_history.append(lon)
        self.lat_history.append(lat)
        self.gantry_pos_history.append(gantry_position)
        if len(self.lon_history) > self.max_history_len:
            self.lon_history.pop(0)
            self.lat_history.pop(0)
            self.gantry_pos_history.pop(0)

        nearest_stack_pos, nearest_stack_data, nearest_stack_id = self.map.get_nearest_stack(gantry_position)
        gantry_left_deviation, gantry_right_deviation, on_position_distance_1, on_position_distance_2 = cal_vis_info(
            gantry_deviation, gantry_angle
        )

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"gantry_pos_frame"

        msg.header = msg_header
        msg.block = nearest_stack_data["block_name"]  # type: ignore
        msg.bay_no = nearest_stack_data["stack_name"]  # type: ignore TODO 贝位号应该通过检测得到
        msg.bay_size = nearest_stack_data["stack_type"]  # type: ignore

        msg.gantry_pos = gantry_position
        msg.gps_position = [lon, lat]
        msg.gantry_deviation = int(gantry_deviation * 1000)
        msg.gantry_angle = gantry_angle
        msg.gps_state = gps_state
        msg.bay_on_position = bool(
            abs(gantry_position - nearest_stack_pos) < 0.03
        )  # 与最近的贝位位置小于3cm算是在位置上，后面应该通过其它方式 TODO
        msg.in_auto_alignment_range = bool(
            abs(gantry_position - nearest_stack_pos) < 1
        )  # 与最近的贝位位置小于1m算是在自动对贝范围上，后面应该通过其它方式 TODO
        msg.on_position_distance_1 = int(on_position_distance_1)
        msg.on_position_distance_2 = int(on_position_distance_2)
        msg.gantry_left_deviation = int(gantry_left_deviation)
        msg.gantry_right_deviation = int(gantry_right_deviation)
        msg.offset_from_bay_center = gantry_position - nearest_stack_pos

        # 使用缓存的视觉定位结果
        msg.vision_pos_state = vision_pos_state
        msg.vision_offset = float(vision_offset)

        # TODO 判断结果是否可用
        # TODO 纠偏距离超过125mm时 ， 触发上报 ， 转人工操作
        # 如果需要纠偏的水平距离超过125mm ，  msg.auto_steering_permit == False
        if abs(agss1 - 0.9) < 0.125 and abs(agss2 - 0.9) < 0.125:
            msg.auto_steering_permit = True  # TODO 根据偏差or定位数值判断是否允许纠偏
        else:
            msg.auto_steering_permit = False

        msg.trust_state = 1
        self.gantry_pos_publisher.publish(msg)

    def check_sensor_ready(self):
        """
        检查传感器是否准备就绪
        """
        if self.plc_info is None:
            self.logger.warning("未收到PLC数据")
            return False
        if self.gga_data is None or self.rmc_data is None or self.vtg_data is None:
            self.logger.warning("未收到GGA、RMC或VTG数据")
            return False
        if self.theta_vis is None:
            self.logger.warning("未收到视觉传感器数据")
            return False
        # if len(self.obj_lst) == 0:
        #     return False
        if self.gga_data.gps_qual != 4 and self.gga_data.gps_qual != 5:
            self.logger.warning(f"GGA数据质量不合格, 无法进行定位, gps_qual={self.gga_data.gps_qual}")
            return False

        return True


def get_rmc_info(lat, lon, ALGL_CONFIG: AlglGantryPositionConfig):
    """
    按经纬度计算UTM坐标
    """
    east, north, _, _ = utm.from_latlon(lat, lon)

    # 从配置读取RMC参数
    k1 = ALGL_CONFIG.RMC_KAPPA1
    k2 = ALGL_CONFIG.RMC_KAPPA2
    b = ALGL_CONFIG.RMC_BIAS

    # return gantry_positon, gantry_deviation
    return k1 * east + k2 * north + b


# def find_lane(mask):
#     """
#         input: 二值图(mask)
#     """
#     histogram = np.sum(
#         mask[mask.shape[0] // 2 :, :], axis=0
#     )  # 取下半张图或者整张图 -- np.sum(mask[mask.shape[0] // 2 :, :], axis=0)
#     midpoint = int(histogram.shape[0] // 2)

#     leftx_base = np.argmax(histogram[:midpoint])
#     rightx_base = np.argmax(histogram[midpoint:]) + midpoint

#     # 设置向上（向前）滑动的窗口的尺寸

#     # 20 - 20
#     window_h = 10
#     window_w = 20  # 左右各 window_w ; 共2倍的window_w

#     # 设置minpix pre-window ;
#     minpix = 80 # 150

#     # Identify the x and y positions of all nonzero pixels in the image
#     nonzero = mask.nonzero()
#     nonzeroy = np.array(nonzero[0])
#     nonzerox = np.array(nonzero[1])

#     # Current positions to be updated later for each window in nwindows
#     # 左右两个车道的初始位置（window的初始横坐标）
#     leftx_current = leftx_base
#     rightx_current = rightx_base

#     # Create empty lists to receive left and right lane pixel indices
#     left_lane_inds = []
#     right_lane_inds = []

#     # move window left and right
#     n_window = int(histogram.shape[0] // window_h)  # 计算窗口的数量 --- 向下整除

#     count_l = 0
#     count_r = 0

#     result_left_x = []
#     result_left_y = []
#     result_right_x = []
#     result_right_y = []

#     for i in range(n_window):
#         #
#         win_y_low = mask.shape[0] - (i + 1) * window_h
#         win_y_high = mask.shape[0] - i * window_h
#         win_xleft_low = leftx_current - window_w
#         win_xleft_high = leftx_current + window_w
#         win_xright_low = rightx_current - window_w
#         win_xright_high = rightx_current + window_w

#         # Identify the nonzero pixels in x and y within the window #
#         good_left_inds = (
#             (nonzeroy >= win_y_low)
#             & (nonzeroy < win_y_high)
#             & (nonzerox >= win_xleft_low)
#             & (nonzerox < win_xleft_high)
#         ).nonzero()[0]
#         good_right_inds = (
#             (nonzeroy >= win_y_low)
#             & (nonzeroy < win_y_high)
#             & (nonzerox >= win_xright_low)
#             & (nonzerox < win_xright_high)
#         ).nonzero()[0]

#         left_lane_inds.append(good_left_inds)
#         right_lane_inds.append(good_right_inds)

#         # If you found > minpix pixels, recenter next window on their mean position
#         if len(good_left_inds) > minpix:
#             leftx_current = int(np.mean(nonzerox[good_left_inds]))
#         if len(good_right_inds) > minpix:
#             rightx_current = int(np.mean(nonzerox[good_right_inds]))

#         if len(good_left_inds) > 0:
#             count_l += 1

#         if len(good_right_inds) > 0:
#             count_r += 1

#     # Concatenate the arrays of indices (previously was a list of lists of pixels)
#     try:
#         left_lane_inds = np.concatenate(left_lane_inds)
#         right_lane_inds = np.concatenate(right_lane_inds)
#     except ValueError:
#         # Avoids an error if the above is not implemented fully
#         pass

#     # Extract left and right line pixel positions
#     leftx = nonzerox[left_lane_inds]
#     lefty = nonzeroy[left_lane_inds]
#     rightx = nonzerox[right_lane_inds]
#     righty = nonzeroy[right_lane_inds]

#     st = np.dstack((mask, mask, mask))
#     for t in range(len(lefty)):

#         cv2.circle(st, (leftx[t], lefty[t]), 2, (0, 255, 0), -1)
#     for y in range(len(righty)):
#         cv2.circle(st, (rightx[y], righty[y]), 2, (255, 0, 0), -1)


#     if count_l < 8:
#         slope_l = 0
#         intercepy_l = 0

#     if count_r < 8:
#         slope_r = 0
#         intercepy_r = 0

#     x = np.array(leftx)
#     y = np.array(mask.shape[0] - lefty)

#     # 使用 numpy.polyfit 函数进行线性拟合，1 表示线性
#     coefficients_l = np.polyfit(x, y, 1)

#     x2 = np.array(rightx)
#     y2 = np.array(mask.shape[0] - righty)
#     coefficients_r = np.polyfit(x2, y2, 1)

#     if count_l < 10:
#         coefficients_l = [0, 0]

#     if count_r < 10:
#         coefficients_r = [0, 0]

#     return coefficients_l, coefficients_r


# 离图像中心的偏移,暂时不用
# def compute_offset(k, b, image_width, image_height):
#     x_bottom = (image_height - b) / k if k != 0 else image_width / 2
#     center_x = image_width / 2
#     offset = x_bottom - center_x
#     return offset


def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    rclpy.init(args=args)
    logger = node.get_logger("gantry_position_node")
    gantry_position_node = GantryPositionNode()

    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop

        run_ros_custom_loop(gantry_position_node, freq=0.05, spin_interval=0)
    except KeyboardInterrupt:
        logger.warning("Caught KeyboardInterrupt, shutting down gantry_position_node...")
    except ExternalShutdownException:
        logger.warning("外部请求节点关闭，gantry_position_node 正常退出")
    except Exception as e:
        logger.error(f"gantry_position_node异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁（exception_reporter会自动上报退出异常）
        try:
            gantry_position_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()
