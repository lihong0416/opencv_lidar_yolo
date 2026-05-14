from queue import Empty, Full
import traceback
from typing import Any
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from rtg_common_package.data_objects.api_msg import GuideStatus
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from rtg_common_package.base.camera_base import FrameStruct
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package import plc_utils
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter, AlgorithmServiceNodeBase
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
from std_msgs.msg import Header
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from rtg_algorithm_interfaces.msg import ExecStatusMsg, AntiSmashMsg, TruckLandPos
from algl_side_safety_package.process_utils.imu_data_utils import ImuSampleData, current_signal_status, inormal_detection, save_debug_fig, save_debug_data
from algl_side_safety_package.workers.process_pointcloud_smash import PointcloudSmashProcess, PointcloudTruckProcess
from algl_side_safety_package.workers.process_locate_container import PointcloudLocateContainerProcess
import time
from multiprocessing import Queue, Process
from algorithms_package.algl_utils.ImageProcess import ImageProcess
import numpy as np
from rtg_common_package.data_objects.enums.rtg_enum import SpreaderSizeEnum, ActionTypeEnum, PositionTypeEnum
from algorithms_package.algl_utils.config_util import get_algl_config
from rtg_algorithm_interfaces.msg import DataSyncMsg
from rtg_common_package.lidar_utils import pc2_to_ndarray
from rtg_algorithm_interfaces.msg import (TruckOcrMsg, ImageData, RecognizeResult, PickContainerMsg,
                                          GuidTask, GuidRes, TruckDetectMsg)
from algl_truck_detect_package.data_objects import (
    GuidState,
)
import enum
import threading

from rtg_dao_package.enums import (
    DeviceTypeEnum,
)


class DetectTruckState(enum.IntEnum):
    """引导状态，0=未引导 1=引导中 2=引导到位 3=故障"""
    
    NO_ACTIVE = 0
    COLLECTING = 1
    DETECTING = 2
    DETECT_ERROR = 3

class PickContainerState(enum.IntEnum):
    """引导状态，0=未引导 1=引导中 2=引导到位 3=故障"""
    
    NO_ACTIVE = 0
    COLLECTING = 1
    COMPLETE = 2


class PointcloudSmashDetNode(AlgorithmServiceNodeWithExceptionReporter):
    def __init__(self, smash_input_queue: Queue, smash_output_queue: Queue, 
                 truck_input_queue: Queue, truck_output_queue: Queue,
                 side_input_queue: Queue, side_output_queue: Queue):
        
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(27))
        # self.logger.info(f"Init ImuAntiSmashNode with device (name, id) list:\n{[(self.config.device_list[i].name, self.config.device_list[i].id, self.config.device_list[i].get_topic_str) for i in range(len(self.config.device_list))]}")
        
        self.smash_detmsg = smash_input_queue
        self.smash_result = smash_output_queue
        
        self.truck_detmsg = truck_input_queue
        self.truck_result = truck_output_queue
        
        self.side_detmsg = side_input_queue
        self.side_result = side_output_queue

        self.imu_board_smash_state: int = 0 # imu判断防压
        self.cam_board_smash_state: int = 0 # 视觉判断防压
        self.pos_board_smash_state: int = 0 # 位置判断防压
        self.send_board_smash_state: int = 0 # 上一次发送的结果

        # self.plc_info: PlcRtgStatus | Any = None
        """判断是否是手动模式"""
        self.is_mode_manual = False
        self.region_has_truck = False
        
        self.plc_hoist_height: float | Any = None
        self.plc_hoist_velocity: float | Any = None
        self.plc_trolley_pos: float | Any = None
        self.plc_spreader_locked: bool | Any = None
        self.plc_spreader_landed: bool | Any = None
        self.plc_spreader_size: str | Any = None

        self.task_id = 0
        self.last_pick_id = 0
        self.task_object_height: float | Any = 2.9
        self.task_truck_type: str | Any = "ITK"
        self.task_action_type: int | Any = None  # 动作类型，用于判断是否为放箱作业
        self.task_position_type: int | Any = None  # 位置类型，用于判断是否为车道侧

        self.truck_trolley_pos: float = 0.45
        self.truck_gantry_pos: float = 0.0

        self.imu_roll_deg: float | Any = None
        self.imu_pitch_deg: float | Any = None
        self.imu_yaw_deg: float | Any = None

        self.imu_sample_data = ImuSampleData() 
        self.image_process = ImageProcess()

        self.imu_sampler = self.create_timer(0.02, self._timer_imu_sample)
        self.imu_checker = self.create_timer(0.5, self._timer_imu_check)
        self.pos_checker = self.create_timer(0.1, self._timer_pos_check)
        
        self.guid_state = GuidState.UNGUID
        self.detect_state = DetectTruckState.NO_ACTIVE
        self.pick_or_drop = 0
        self.pick_container_state = PickContainerState.NO_ACTIVE
        

        # 检测集卡方向请求id
        self.truck_req_id = 0
        # 检测集装箱距离id
        self.pick_req_id = 0
        
        self._init_subscribers()

        qos_profile_sensor_data.depth=1
        
        self.anti_smash_publisher: Publisher = self.create_publisher(
            msg_type=AntiSmashMsg,
            topic="/algl/AntiSmashMsg",
            qos_profile=qos_profile_sensor_data
        )
        
        self.pick_container_publisher: Publisher = self.create_publisher(
            msg_type=PickContainerMsg,
            topic="/algl/PickContainerMsg",
            qos_profile=qos_profile_sensor_data
        )
          
        self.logger.warning("开始测试时")
        self._refresh_state()
        
    
    def _init_subscribers(self):
        
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth = 1
        
        self.exec_status_subscriber = self.create_subscription(
            msg_type=ExecStatusMsg, 
            topic="/rtg/task_exec_status", 
            callback=self._exec_status_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )
        
        self.data_sync_sub = self.create_subscription(
            DataSyncMsg,
            "/rtg/lidar_side_sync",
            self._data_sync_side_callback,
            qos_profile=qos_profile_sensor_data,
            callback_group=cb_group
        )
        
        self.data_sync_sub = self.create_subscription(
            DataSyncMsg,
            "/rtg/lidar_top_sync",
            self._data_sync_top_callback,
            qos_profile=qos_profile_sensor_data,
            callback_group=cb_group
        )
        
        self.guid_res_subscriber = self.create_subscription(
            msg_type=GuidRes, 
            topic="/algl/GuidRes", 
            callback=self._guid_res_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )
        
        self.truck_detect_subscriber = self.create_subscription(
            msg_type=TruckDetectMsg, 
            topic="/algl/TruckDetectMsg", 
            callback=self._truck_detect_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )
        
        self.truck_land_subscriber = self.create_subscription(
            msg_type=TruckLandPos, 
            topic="/algl/TruckLandPos", 
            callback=self._truck_land_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )
        
        self.truck_detect_subscriber = self.create_subscription(
            msg_type=GuidTask, 
            topic="/algl/GuidTask", 
            callback=self._guid_task_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )
        
        self.cam_res_checker = self.create_timer(
            0.04, 
            self._get_res_timer, 
            callback_group=cb_group)
        
        plc = [device for device in self.config.device_list if device.type is DeviceTypeEnum.PLC]
        plc_topic = plc[0].get_topic_str()
        
        self.plc_detect_subscriber = self.create_subscription(
            msg_type=PlcMsg, 
            topic=plc_topic, 
            callback=self._plc_callback2,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )
        
    def _guid_task_callback(self, msg:GuidTask):
        """任务状态"""
        # 1=抓箱, 2=放箱 (防压导板检测需要放箱操作)
        self.pick_or_drop = msg.pick_or_drop
        pass
    
    def _truck_detect_callback(self, msg:TruckDetectMsg):
        """集卡检测回调"""
        self.region_has_truck = msg.region_has_truck
        pass
    
    def _guid_res_callback(self, msg:GuidRes):
        self.guid_state = msg.guid_state
        pass
    
    def _plc_callback(self, msg: PlcMsg):
        pass
    
    def _plc_callback2(self, msg: PlcMsg):
        # 处理PLC消息
        if msg is not None:
            self.plc_hoist_height = msg.hoist_height
            self.plc_hoist_velocity = msg.hoist_velocity 
            self.plc_trolley_pos = msg.trolley_pos
            self.plc_spreader_landed = msg.spreader_landed
            self.plc_spreader_locked = msg.spreader_lock
            self.is_mode_manual = msg.ctrl_mode_manual and msg.ctrl_mode_remote
            
            if msg.spreader_20f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_20
            elif msg.spreader_40f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_40
            elif msg.spreader_45f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_45
        
        # 测试用
        # self.task_action_type = ActionTypeEnum.LAND
        # self.task_position_type = PositionTypeEnum.CT
        # self.pick_or_drop = 1
        # self.guid_state = GuidState.GUID_POSITION


        pick_condition = self.pick_or_drop == 1 and self.guid_state == GuidState.GUID_POSITION and self.plc_spreader_landed is False and self.plc_spreader_locked is False
  
        if pick_condition and self.task_id == self.last_pick_id: 
            if self.pick_container_state == PickContainerState.NO_ACTIVE:
                self.pick_req_id = self.pick_req_id + 1
                self.pick_container_state = PickContainerState.COLLECTING
        else:
            if self.pick_container_state == PickContainerState.COMPLETE:
                msg2 = PickContainerMsg()
                msg_header = Header()
                msg_header.stamp = self.get_clock().now().to_msg()
                msg_header.frame_id = f"PickContaienr_{self.pick_req_id}"
                msg2.header = msg_header
                msg2.target_pos = -1.0
                msg2.state = 0
                self.pick_container_publisher.publish(msg2)
            self.pick_container_state = PickContainerState.NO_ACTIVE
            
        self.last_pick_id = self.task_id
                
        #手动检测条件
        is_manual_condiction = self.is_mode_manual and self.region_has_truck
        
        #离开检测条件         
        is_condition = (self.guid_state == GuidState.GUID_POSITION and self.task_action_type == ActionTypeEnum.LAND and self.task_position_type == PositionTypeEnum.CT )
        
        is_condition = (is_manual_condiction or is_condition) and self.task_truck_type == "ITK" and self.pick_or_drop == 2
        
        #进入检测条件
        is_condition2 =  is_condition and self.plc_trolley_pos < 2.5 and self.plc_spreader_locked and self.plc_hoist_height > 15
        
        # 默认状态 到 检测状态 （检测集卡位置条件）   
        if self.detect_state == DetectTruckState.NO_ACTIVE:
            # 检查引导，任务情况 进入检测需要条件
            if is_condition2 is True:
                # 检测PLC情况
                self.truck_req_id = self.truck_req_id + 1
                self.detect_state = DetectTruckState.COLLECTING
                self.truck_obb = None
                self.z_max = 0
        
        else:
            # 到 没有准备状态，自动清理内容 退出检测需要条件
            if is_condition is False: 
                self.truck_req_id = self.truck_req_id + 1
                self.detect_state = DetectTruckState.NO_ACTIVE
            
            
    def _data_sync_top_callback(self, sync_msg: DataSyncMsg):
        
        msg = None
        for plc_msg in sync_msg.plc_msg_list:
            msg = plc_msg
            
        if msg is not None:
            plc_hoist_height = msg.hoist_height
            plc_hoist_velocity = msg.hoist_velocity 
            plc_trolley_pos = msg.trolley_pos
            plc_trolley_velocity = msg.trolley_velocity 
            plc_spreader_landed = msg.spreader_landed
            plc_spreader_locked = msg.spreader_lock
            # truck_req_id = self.truck_req_id
                
            if self.detect_state == DetectTruckState.COLLECTING:
                
                
                dict_data = {}
                # 点云数据
                for pc in sync_msg.pointcloud_list:
                    pts = pc2_to_ndarray(pc)
                    dict_data[pc.header.frame_id] = pts
                    
                # print( f"top {self.detect_state} {dict_data.keys()}")
                    
                try:
                    if self.truck_detmsg.qsize() > 4:
                        try:
                            self.truck_detmsg.get_nowait()
                        except Empty:
                            pass
                        
                        
                    # print(f"put 2 {truck_req_id} {plc_hoist_height} {self.plc_spreader_size} {plc_trolley_pos} {dict_data.keys()}")
                    # 放入顶部雷达数据
                    self.truck_detmsg.put((dict_data, self.truck_req_id, 2, self.plc_spreader_size, plc_hoist_height, plc_hoist_velocity, plc_trolley_pos, plc_trolley_velocity), timeout=0.1)
                except Full:
                    pass 
        pass
    
    def _data_sync_side_callback(self, sync_msg: DataSyncMsg):
        
        msg = None
        for plc_msg in sync_msg.plc_msg_list:
            msg = plc_msg
            
        if msg is not None:
            plc_hoist_height = msg.hoist_height
            plc_hoist_velocity = msg.hoist_velocity 
            plc_trolley_pos = msg.trolley_pos
            plc_trolley_velocity = msg.trolley_velocity 
            plc_spreader_landed = msg.spreader_landed
            plc_spreader_locked = msg.spreader_lock
            # truck_req_id = self.truck_req_id
        
        if self.pick_container_state == PickContainerState.COLLECTING:
            
            dict_data = {}
            # 点云数据
            for pc in sync_msg.pointcloud_list:
                pts = pc2_to_ndarray(pc)
                dict_data[pc.header.frame_id] = pts
                
            # print( f"side {self.detect_state}")
                
            try:
                if self.side_detmsg.qsize() > 4:
                    try:
                        self.side_detmsg.get_nowait()
                    except Empty:
                        pass
                # 放入侧边雷达数据
                # print(f"put 3 {self.truck_req_id} {self.plc_hoist_height} {self.plc_spreader_size} {dict_data.keys()}")
                self.side_detmsg.put((dict_data, self.pick_req_id, 0, self.plc_spreader_size, plc_hoist_height, plc_hoist_velocity, plc_trolley_pos, plc_trolley_velocity), timeout=0.1)
            except Full:
                pass 
            pass
            
        # 输入检测数据
        if self.detect_state == DetectTruckState.COLLECTING:
            
            
            dict_data = {}
            # 点云数据
            for pc in sync_msg.pointcloud_list:
                pts = pc2_to_ndarray(pc)
                dict_data[pc.header.frame_id] = pts
                
            # print( f"side {self.detect_state}")
                
            try:
                if self.truck_detmsg.qsize() > 4:
                    try:
                        self.truck_detmsg.get_nowait()
                    except Empty:
                        pass
                # 放入侧边雷达数据
                # print(f"put 1 {self.truck_req_id} {self.plc_hoist_height} {self.plc_spreader_size} {dict_data.keys()}")
                self.truck_detmsg.put((dict_data, self.truck_req_id, 1, self.plc_spreader_size, plc_hoist_height, plc_hoist_velocity, plc_trolley_pos, plc_trolley_velocity), timeout=0.1)
            except Full:
                pass 
                
                
        try:
            # 手动检测
            is_manual_condiction = self.is_mode_manual and self.region_has_truck
            
            # 检测条件
            is_condition = self.guid_state == GuidState.GUID_POSITION and self.task_action_type == ActionTypeEnum.LAND and self.task_position_type == PositionTypeEnum.CT
            
            # 防压检测条件
            is_condition3 = (is_manual_condiction or is_condition) and self.task_truck_type == "ITK" and self.plc_trolley_pos < 2.5 and self.pick_or_drop == 2 and self.plc_spreader_locked and self.plc_hoist_height < 10
            
            # 应该检测，如果没有初始化
            if is_condition3:   
            
                if self.detect_state == DetectTruckState.DETECTING: 
                        
                    dict_data = {}
                    # 点云数据
                    for pc in sync_msg.pointcloud_list:
                        pts = pc2_to_ndarray(pc)
                        dict_data[pc.header.frame_id] = pts
                
                    try:
                        if self.smash_detmsg.qsize() > 2:
                            try:
                                self.smash_detmsg.get_nowait()
                            except Empty:
                                pass
                            
                        self.smash_detmsg.put((dict_data, self.truck_obb, self.z_max, self.plc_hoist_height, self.plc_spreader_size), timeout=0.1)
                    except Full:
                        pass
                    
                else: 
                    # 没有初始化报告
                    self.logger.error("没有初始化检测模块")
                    self.cam_board_smash_state = 1        
                            
        except:
            self.logger.error(traceback.format_exc())       
        return
    
    # 获得结果
    def _get_res_timer(self):
        
        # 条件不满足
        if self.pick_container_state == PickContainerState.COLLECTING:
            # 获得定位数据
            if self.side_result.qsize() > 0:
                result = self.side_result.get(timeout = 0.1)
                if result["is_complete"] and result["req_id"] == self.pick_req_id:
                    self.target_pos = result["target_pos"]
                    self.logger.info(f'带箱小车位置={ self.target_pos }')
                    
                    msg = PickContainerMsg()
                    msg_header = Header()
                    msg_header.stamp = self.get_clock().now().to_msg()
                    msg_header.frame_id = f"PickContaienr_{self.pick_req_id}"
                    msg.header = msg_header
                    msg.target_pos = self.target_pos
                    msg.state = 1
                    self.pick_container_publisher.publish(msg)
                    self.pick_container_state = PickContainerState.COMPLETE

            
                    
        if self.detect_state == DetectTruckState.COLLECTING:
            # 获得定位数据
            if self.truck_result.qsize() > 0:
                result = self.truck_result.get(timeout = 0.1)
                if result["is_complete"] and result["req_id"] == self.truck_req_id:
                    self.truck_obb = result["truck_obb"]
                    self.z_max = result["z_max"]
                    self.detect_state = DetectTruckState.DETECTING

        if self._should_skip_safety_report():
            self.cam_board_smash_state = 0
            self._refresh_state()
            return
        
        if self.smash_result.qsize() > 0:
            # 着箱状态判断：已着箱时跳过检测
            is_safe = self.smash_result.get(timeout=0.1)
            
            if is_safe:
                self.cam_board_smash_state = 0
            else:
                self.cam_board_smash_state = 1
                # self.logger.warning(f"camera 检测到防压异常 {is_safe}")

        self._refresh_state()
        
        
    def _exec_status_callback(self, msg: ExecStatusMsg):
        if msg is None:
            self.logger.warning(f"recv none ExecStatusMsg {str(msg)}")
            return

        self.task_id = msg.task_id
        self.task_truck_type = msg.truck_type #集卡类型
        self.task_object_height = msg.object_height
        self.task_action_type = msg.action_type  # 保存动作类型，用于判断是否为放箱作业
        self.task_position_type = msg.position_type  # 保存位置类型，用于判断是否为车道侧
        pass

    def _truck_land_callback(self, msg: TruckLandPos):
        if msg.land_y != 9999.0: #  9999.0 为未识别数值
            self.truck_gantry_pos = msg.land_y 
        else:
            self.truck_gantry_pos = 0.0
        self.truck_trolley_pos = msg.land_x

    def _should_skip_safety_report(self) -> bool:
        """
        判断是否应该跳过安全上报
        
        当着箱信号为True时，应该跳过不安全上报（表示已经着箱）
        注意：正常没有着箱的情况下，闭锁状态是需要检测的（吊具带箱下降需要防压检测）
        
        Returns:
            True: 应该跳过安全上报（已着箱）
            False: 正常进行安全检测
        """
        if self.plc_spreader_landed:
            return True
        if not self.plc_spreader_locked:
            return True
        return False

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
       pass

    def _imu_callback(self, msg: ImuMsg, id: int):
        # print('imu', msg)
        if msg is None:
            self.logger.warning("Received None IMU message")
            return
        self.imu_roll_deg = msg.roll_deg
        self.imu_pitch_deg = msg.pitch_deg
        self.imu_yaw_deg = msg.yaw_deg

    def _rtk_callback(self, msg):
        pass
    
    def _lidar_callback(self, msg: PointCloud2, id: int):
        
        pass

    def _timer_imu_sample(self, ):
        """
            定时0.02采样数据
        """
        # 车道侧起升开始下降
        # if self.plc_trolley_pos < 1.0 and self.plc_hoist_height < 20.0:
            # self.logger.info(f"{self.imu_pitch_deg}, {self.imu_roll_deg}")
        if (self.imu_pitch_deg is not None) and (self.imu_roll_deg is not None) \
            and (self.plc_hoist_height is not None):
            self.imu_sample_data.update(time_stamp=time.time(), 
                                        pitch_deg=self.imu_pitch_deg, 
                                        roll_deg=self.imu_roll_deg,
                                        hoist_height=self.plc_hoist_height)
        # else:
        #     self.imu_sample_data.refresh()

        # # 找箱后刷新数据
        if self.plc_spreader_landed:
            self.imu_sample_data.refresh()
        
    def _timer_imu_check(self, ):
        """
            定时0.5检查数据imu采样数据
        """
        if len(self.imu_sample_data.time_stamps) < 750:
            return
        
        # 着箱状态判断：已着箱时跳过检测
        if self._should_skip_safety_report():
            self.imu_board_smash_state = 0
            self._refresh_state()
            return
        
        # 检查是否为车道侧放箱任务
        is_landing_to_ct = (self.task_action_type is not None and self.task_action_type == ActionTypeEnum.LAND.value and
                           self.task_position_type is not None and self.task_position_type == PositionTypeEnum.CT.value)
        
        # 起升往上时不检测（防止抓箱后上升误报）
        if self.plc_hoist_velocity is not None and self.plc_hoist_velocity > 0.0:
            self.imu_board_smash_state = 0
            self._refresh_state()
            return
        
        # 只有车道侧放箱任务时才检测
        if not is_landing_to_ct:
            self.imu_board_smash_state = 0
            self._refresh_state()
            return
        
        # 检查位置和高度条件
        if (self.plc_trolley_pos is None or self.plc_trolley_pos >= 2.5 or
            self.plc_hoist_height is None or self.plc_hoist_height >= 10.5):
            self.imu_board_smash_state = 0
            self._refresh_state()
            return
        
        tik = time.time()
        pitch_signal = np.array(self.imu_sample_data.pitch_degs)
        roll_signal = np.array(self.imu_sample_data.roll_degs)
        time_stamps = np.array(self.imu_sample_data.time_stamps)
        hoist_heights = np.array(self.imu_sample_data.hoist_height)
        
        # if self.ALGL_CONFIG.DEBUG
        # save_debug_fig(time_stamps, pitch_signal, roll_signal, hoist_heights)             
        # save_debug_data(time_stamps, pitch_signal, roll_signal, hoist_heights) 
        # cntr_smash 与集装箱碰撞 车道侧 / 起升
        # board_smash 与车板前后前后导板碰撞 
        # normal_smash 与
        check_mode = "normal_smash"

        if self.plc_hoist_height is not None and self.plc_trolley_pos is not None:
            if (4.7 < self.plc_hoist_height < 7.5) and (self.plc_trolley_pos < 1.0):
                check_mode = "cntr_smash" 
            if (self.plc_hoist_height < 4.7) and (self.plc_hoist_velocity < 0.0): # 地处起升往下
                check_mode = "board_smash"

        pitch_period_fft, pitch_main_amplitude, pitch_mean_val, \
            roll_period_fft, roll_main_amplitude, roll_mean_val = current_signal_status(pitch_signal, roll_signal, time_stamps,)

        pitch_value, roll_value = self.imu_pitch_deg, self.imu_roll_deg

        if inormal_detection(pitch_value, roll_value, pitch_main_amplitude, pitch_mean_val, roll_main_amplitude, roll_mean_val, check_mode):
            self.imu_board_smash_state = 1
            # self.logger.warning("imu 检测到防压异常, pitch_value:{}, roll_value{}, pitch_main_amplitude:{}, pitch_mean_val:{}, roll_main_amplitude:{}, roll_mean_val:{}".format(pitch_value, roll_value, pitch_main_amplitude, pitch_mean_val, roll_main_amplitude, roll_mean_val, check_mode))
        else:
            self.imu_board_smash_state = 0
        # 强制
        self.imu_board_smash_state = 0
        self._refresh_state()
        # self.logger.info(f"imu_anti_smash_check 检测耗时: {time.time()-tik:.4f} 秒, pitch_main_amplitude={pitch_main_amplitude}, roll_main_amplitude={roll_main_amplitude}   ")

    def _timer_imu_save(self):
        pass

    def _timer_pos_check(self):
        # 着箱状态判断：已着箱时跳过检测
        if self._should_skip_safety_report():
            self.pos_board_smash_state = 0
            self._refresh_state()
            return
        
        # 检查是否为车道侧放箱任务
        is_landing_to_ct = (self.task_action_type is not None and self.task_action_type == ActionTypeEnum.LAND.value and
                           self.task_position_type is not None and self.task_position_type == PositionTypeEnum.CT.value)
        
        if (self.plc_trolley_pos is not None) and (self.plc_hoist_height is not None) and (self.plc_hoist_velocity is not None ):
            # 车道侧放箱任务 + 小车位置 < 2.5 + 起升高度 < 10.5 + 起升速度 <= 0
            if is_landing_to_ct and (self.plc_trolley_pos < 2.5) and (self.plc_hoist_height < 10.5) and self.plc_hoist_velocity <= 0.0:
                if abs(self.truck_gantry_pos) > 0.25:
                    self.pos_board_smash_state = 1
                    self.logger.warning(f"truck_gantry_pos={self.truck_gantry_pos}  check board_smash_state={self.pos_board_smash_state}")
                # TODO 并行条件
                elif abs(self.truck_trolley_pos - self.plc_trolley_pos) > 0.3 and (self.plc_hoist_height < 5.5):
                    self.pos_board_smash_state = 1
                    self.logger.warning(f"truck_trolley_pos={self.truck_trolley_pos}|plc_trolley_pos={self.plc_trolley_pos} check board_smash_state={self.pos_board_smash_state}")
                else:
                    self.pos_board_smash_state = 0
                # note 强制位置判断状态
                # self.pos_board_smash_state = 0
            else: # 不满足故障判断条件强制复位
                self.pos_board_smash_state = 0
        else:
            self.pos_board_smash_state = 0
        self._refresh_state()
        


    def _refresh_state(self, state=0):
        anti_truck_board_smash = 0
        # 测试用
        # self.pos_board_smash_state = 0   # 调试时位置判断强制为安全
        
        if (self.cam_board_smash_state!=0) or (self.imu_board_smash_state!=0) or (self.pos_board_smash_state!=0):
            anti_truck_board_smash = 1

        if self.send_board_smash_state != anti_truck_board_smash:
            self.logger.warning(f"发送防压导板状态: {state}, cam_board_smash_state={self.cam_board_smash_state}, imu_board_smash_state={self.imu_board_smash_state}, pos_board_smash_state={self.pos_board_smash_state}")

        self.anti_truck_board_smash = anti_truck_board_smash
        
        msg = AntiSmashMsg()
        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = ""
        msg.header = msg_header
        msg.anti_truck_board_smash = self.anti_truck_board_smash
        msg.anti_truck_container_smash = 0
        self.anti_smash_publisher.publish(msg)

        # self.logger.info(f"发送防压导板状态: {state}")


def main(args=None):
    import multiprocessing
    multiprocessing.set_start_method('spawn')

    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("PointcloudSmashDetNode")
    
    smash_det_queue = multiprocessing.Queue(maxsize=3)
    smash_res_queue = multiprocessing.Queue(maxsize=3)
    
    truck_det_queue = multiprocessing.Queue(maxsize=5)
    truck_res_queue = multiprocessing.Queue(maxsize=5)
    
    side_det_queue = multiprocessing.Queue(maxsize=5)
    side_res_queue = multiprocessing.Queue(maxsize=5)
    
    
    _ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
    
    smash_worker = PointcloudSmashProcess(input_queue=smash_det_queue, output_queue=smash_res_queue)
    smash_worker.start()
    
    truck_worker = PointcloudTruckProcess(input_queue=truck_det_queue, output_queue=truck_res_queue)
    truck_worker.start()


    side_container_worker = PointcloudLocateContainerProcess(input_queue=side_det_queue, output_queue=side_res_queue)
    side_container_worker.start()

    imu_anti_smash_node = PointcloudSmashDetNode(smash_input_queue=smash_det_queue, smash_output_queue=smash_res_queue,
                                                 truck_input_queue=truck_det_queue, truck_output_queue=truck_res_queue,
                                                 side_input_queue=side_det_queue, side_output_queue=side_res_queue)

    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(imu_anti_smash_node, freq=0.02, spin_interval=0)

    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"imu_anti_smash_node 异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁时上报异常
        try:
            imu_anti_smash_node.destroy_node()

            smash_det_queue.close()
            smash_det_queue.cancel_join_thread()
            smash_res_queue.close()
            smash_res_queue.cancel_join_thread()
            
            truck_det_queue.close()
            truck_det_queue.cancel_join_thread()
            truck_res_queue.close()
            truck_res_queue.cancel_join_thread()
            
            side_det_queue.close()
            side_det_queue.cancel_join_thread()
            side_res_queue.close()
            side_res_queue.cancel_join_thread()
            
            if smash_worker.is_alive():
                smash_worker.join()
                smash_worker.kill()
                
            if truck_worker.is_alive():
                truck_worker.join()
                truck_worker.kill()
                
            if side_container_worker.is_alive():
                side_container_worker.join()
                side_container_worker.kill()
                
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e} \n StackTrace: {traceback.format_exc()}")
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()