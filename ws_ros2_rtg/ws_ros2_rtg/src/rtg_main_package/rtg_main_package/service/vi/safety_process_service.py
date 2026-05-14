from dataclasses import dataclass
from threading import RLock
import time
import re

from loguru._logger import Logger as _Logger
from rtg_common_package.data_objects.api_msg import SafetyAlarmStatus, RtgViException

from rtg_dao_package.enums import DeviceTypeEnum

from rtg_common_package.data_objects.enums.rtg_enum import AreaCodeEnum

from ...ros2.visualization_api_node import VisualizationApiNode


@dataclass(slots=True)
class KeyDeviceExceptionInfo:
    device_name: str
    device_type: DeviceTypeEnum
    last_recv_time: float


class SafetyProcessService:
    def __init__(self, logger: _Logger, node: VisualizationApiNode) -> None:
        self.logger: _Logger = logger
        self._node: VisualizationApiNode = node
        self._lock: RLock = RLock()
        self._dict_lock: RLock = RLock()
        self._key_device_disconnected: dict[str, KeyDeviceExceptionInfo] = {}
        self._key_device_quality_bad: dict[str, KeyDeviceExceptionInfo] = {}
        self.spreader_posture_exception: int = 0

    def update_exception_status(self, vi_except: RtgViException) -> None:
        # 根据异常代码更新状态
        if vi_except.exception_code == "E101" or vi_except.exception_code == "E203":  # PLC数据异常
            self._update_device_exception_status(
                r"P\d+", DeviceTypeEnum.PLC, vi_except, self._key_device_disconnected
            )
        elif vi_except.exception_code == "E201":  # 相机连接异常
            self._update_device_exception_status(
                r"C\d+", DeviceTypeEnum.CAMERA, vi_except, self._key_device_disconnected
            )
        elif vi_except.exception_code == "E202":  # 激光雷达连接异常
            self._update_device_exception_status(
                r"L\d+", DeviceTypeEnum.LIDAR, vi_except, self._key_device_disconnected
            )
        elif vi_except.exception_code == "E209":  # 图像质量异常
            self._update_device_exception_status(
                r"C\d+", DeviceTypeEnum.CAMERA, vi_except, self._key_device_quality_bad
            )
        elif vi_except.exception_code == "E210":  # 激光雷达遮挡
            self._update_device_exception_status(
                r"L\d+", DeviceTypeEnum.LIDAR, vi_except, self._key_device_quality_bad
            )

    def _update_device_exception_status(
        self,
        valid_str: str,
        device_type: DeviceTypeEnum,
        vi_except: RtgViException,
        record: dict[str, KeyDeviceExceptionInfo],
    ) -> None:
        match = re.search(valid_str, vi_except.detail)
        if match:
            device_name = match.group()
            with self._dict_lock:
                if vi_except.has_solved:
                    record.pop(device_name, None)
                    self.logger.info(f"关键设备[{device_name}]{vi_except.exception_code}异常已解决")
                else:
                    record[device_name] = KeyDeviceExceptionInfo(device_name, device_type, time.time())
                    self.logger.warning(f"关键设备[{device_name}]{vi_except.exception_code}异常")
        else:
            self.logger.warning(f"[{vi_except.detail}]正则匹配[{valid_str}]失败")

    def _check_device_exception_timeout(self, timeout: float = 120.0) -> None:
        current_time = time.time()
        logs: list[str] = []
        with self._dict_lock:
            for device_name, except_info in list(self._key_device_disconnected.items()):
                if current_time - except_info.last_recv_time > timeout:
                    self._key_device_disconnected.pop(device_name, None)
                    logs.append(f"关键设备[{device_name}]连接异常超时，清除连接状态")

            for device_name, except_info in list(self._key_device_quality_bad.items()):
                if current_time - except_info.last_recv_time > timeout:
                    self._key_device_quality_bad.pop(device_name, None)
                    logs.append(f"关键设备[{device_name}]低质量异常超时，清除低质量状态")

        for log in logs:
            self.logger.info(log)

    def query_safety_status(self) -> SafetyAlarmStatus:
        with self._lock:
            # 检查异常超时（2分钟）
            self._check_device_exception_timeout()

            with self._dict_lock:
                key_camera_disconnect=[name for name, info in self._key_device_disconnected.items() if info.device_type == DeviceTypeEnum.CAMERA]
                key_camera_quality_bad=[name for name, info in self._key_device_quality_bad.items() if info.device_type == DeviceTypeEnum.CAMERA]
                key_lidar_disconnect=[name for name, info in self._key_device_disconnected.items() if info.device_type == DeviceTypeEnum.LIDAR]
                key_lidar_quality_bad=[name for name, info in self._key_device_quality_bad.items() if info.device_type == DeviceTypeEnum.LIDAR]

            # region 减速区域判断
            safety_detect_info_list = self._node.safety_detect_info_list
            # 1前左/3后左
            gantry_left_slow = (
                safety_detect_info_list[AreaCodeEnum.FRONT_LEFT.to_index()].object_distance < 16
                or safety_detect_info_list[AreaCodeEnum.REAR_LEFT.to_index()].object_distance < 16
            )

            gantry_left_stop = (
                safety_detect_info_list[AreaCodeEnum.FRONT_LEFT.to_index()].object_distance < 5
                or safety_detect_info_list[AreaCodeEnum.REAR_LEFT.to_index()].object_distance < 5
            )

            # 2前右/3后右
            gantry_right_slow = (
                safety_detect_info_list[AreaCodeEnum.FRONT_RIGHT.to_index()].object_distance < 16
                or safety_detect_info_list[AreaCodeEnum.REAR_RIGHT.to_index()].object_distance < 16
            )

            gantry_right_stop = (
                safety_detect_info_list[AreaCodeEnum.FRONT_RIGHT.to_index()].object_distance < 5
                or safety_detect_info_list[AreaCodeEnum.REAR_RIGHT.to_index()].object_distance < 5
            )

            # /7=电气房外侧/8=电气房内侧
            if (
                safety_detect_info_list[AreaCodeEnum.ELECTRICAL_ROOM_OUTSIDE.to_index()].has_person 
                or safety_detect_info_list[AreaCodeEnum.ELECTRICAL_ROOM_INSIDE.to_index()].has_person
            ):
                gantry_right_stop = True
                gantry_left_stop = True

            # endregion
            
            # region check spreader pos
            if self._node.spreader_pos_msg is not None:
                if (self._node.spreader_pos_msg.theta_outrange == 2) or (self._node.spreader_pos_msg.zeta_outrange == 2) \
                or (self._node.spreader_pos_msg.roll_outrange == 2) or (self._node.spreader_pos_msg.pitch_outrange == 2):
                    self.spreader_posture_exception = 1 #
                    self.logger.warning(f"theta_outrange={self._node.spreader_pos_msg.theta_outrange} - zeta_outrange={self._node.spreader_pos_msg.zeta_outrange} - roll_outrange={self._node.spreader_pos_msg.roll_outrange} - pitch_outrange={self._node.spreader_pos_msg.pitch_outrange}") 
                else:
                    self.spreader_posture_exception = 0
            # end region

            # init
            safe_status = SafetyAlarmStatus(
                anti_truck_lift=0,
                anti_truck_cabin_smash=0,
                anti_truck_board_smash=self._node.anti_truck_board_smash,
                spreader_posture_exception=self.spreader_posture_exception,
                spreader_container_posture_exception=0,
                anti_truck_container_smash=0,
                stack_container_collision_bay_stop=self._node.stack_container_collision_bay_stop,
                stack_container_collision_bay_limit=self._node.stack_container_collision_bay_limit,
                stack_container_collision_row_stop=self._node.stack_container_collision_row_stop,
                stack_container_collision_row_limit=self._node.stack_container_collision_row_limit,
                object_under_spreader_detected=0,
                object_under_spreader_detected_limit=0,
                seven_tier_alarm=0 if self._node.bay_scan_msg is None else self._node.bay_scan_msg.seven_tier_alarm,
                truck_lane_human_alarm=self._node.truck_lane_human_alarm,
                stack_human_alarm=self._node.stack_human_alarm,
                gantry_1_human_alarm=0,
                gantry_2_human_alarm=0,
                gantry_3_human_alarm=0,
                gantry_4_human_alarm=0,
                eRoom_outSide_human_alarm=0,
                gantry_out_track=0,
                key_camera_disconnect=key_camera_disconnect,
                key_camera_quality_bad=key_camera_quality_bad,
                key_lidar_disconnect=key_lidar_disconnect,
                key_lidar_quality_bad=key_lidar_quality_bad,
                plc_data_lost=int(any(info.device_type == DeviceTypeEnum.PLC for info in self._key_device_disconnected.values())),
                area_safety_detection_list=self._node.safety_detect_info_list,
                gantry_left_slow=gantry_left_slow,
                gantry_right_slow=gantry_right_slow,
                gantry_left_stop=gantry_left_stop,
                gantry_right_stop=gantry_right_stop,
                lidar_hoist_height_not_equal=(self._node.spreader_pos_msg.lidar_hoist_height_not_equal if self._node.spreader_pos_msg else 0),
            )

            if safe_status.seven_tier_alarm == 1:
                self.logger.error(f"seven tier alarm")

            # 集卡防吊起
            safe_status.anti_truck_lift = self._node.anti_truck_lift

            # 空吊具，但吊具重量不对
            if (self._node.plc_info.spreader_lock == False or self._node.plc_info.spreader_unlock == True) and (
                self._node.plc_info.spreader_weight > 0.1 and self._node.plc_info.hoist_height > 2.88
            ):
                safe_status.spreader_container_posture_exception = 1

            # if (self._node.plc_info.trolley_pos < 1 and self._node.plc_info.hoist_height < 10.5):
            #     safe_status.anti_truck_cabin_smash = 1
            if any((
                self._node.c14_side_cabin_smash,
                self._node.c15_side_cabin_smash,
                self._node.c16_side_cabin_smash,
                self._node.c17_side_cabin_smash,
                self._node.c22_top_cabin_smash,
            )):
                safe_status.anti_truck_cabin_smash = 1
                self.logger.warning(
                    f"anti_truck_cabin_smash_warning: c14={self._node.c14_side_cabin_smash}|c15={self._node.c15_side_cabin_smash}|c16={self._node.c16_side_cabin_smash}|c17={self._node.c17_side_cabin_smash}|c8/9/22={self._node.c22_top_cabin_smash}"
                )

            # 防打保龄2D激光检测到吊具下方停止信号，更新吊具下方障碍物状态
            stack_container_collision_hoist_stop = self._node.stack_container_collision_hoist_stop
            if stack_container_collision_hoist_stop == 2:
                safe_status.object_under_spreader_detected = 1
            elif stack_container_collision_hoist_stop == 3:
                safe_status.object_under_spreader_detected_limit = 1
            elif stack_container_collision_hoist_stop == 1:
                safe_status.object_under_spreader_detected_limit = 2

            # TODO 开底视觉叠偏和2D激光综合判断未实现
            # 叠箱异常检测，默认0=OK，2=叠箱异常、1=开底异常
            safe_status.landing_fault_detected = 0
            if self._node.plc_info.spreader_landed and self._node.stack_Land_state == 0:
                safe_status.landing_fault_detected = 2  # 叠箱异常
                self.logger.warning(f"landing fault 2d detected: stack_Land_state={self._node.stack_Land_state}")

            # 开底视觉叠偏
            if self._node.vision_land_fault == 1:
                safe_status.landing_fault_detected = self._node.vision_land_fault
                self.logger.warning(f"landing fault vision detected: stack_Land_state={self._node.vision_land_fault}")

            # region block the LPCS alarm
            # !!! TODO 故障屏蔽强制
            # safe_status.stack_container_collision_row_limit = 0
            # safe_status.stack_container_collision_row_stop = 0
            # safe_status.stack_container_collision_bay_stop = 0
            # safe_status.stack_container_collision_bay_limit = 0
            # safe_status.eRoom_outSide_human_alarm = 0
            # safe_status.stack_human_alarm = 0

            return safe_status
