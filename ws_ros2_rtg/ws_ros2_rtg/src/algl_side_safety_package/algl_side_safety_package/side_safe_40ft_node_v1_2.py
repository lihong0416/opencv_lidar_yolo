from queue import Empty, Full
import traceback
from typing import Any
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from sympy import im
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from rtg_common_package.base.camera_base import FrameStruct
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package import plc_utils
from rclpy.publisher import Publisher
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter, AlgorithmServiceNodeBase
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
import time
from multiprocessing import Queue, Process
from algorithms_package.algl_utils.ImageProcess import ImageProcess
import numpy as np
from multiprocessing import Queue, Process
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rtg_common_package.data_objects.enums.rtg_enum import SpreaderSizeEnum
from algorithms_package.algl_utils.config_util import get_algl_config
from rtg_algorithm_interfaces.msg import ExecStatusMsg, TruckDetectMsg, SideSafetyMsg, RecognizeResult, ImageData
from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from algl_side_safety_package.workers.process_cabin_smash import SideTruckCabinSmashProcess
from algl_side_safety_package.workers.process_side_safe import SideSafeProcess
from algl_side_safety_package.workers.process_truck_lift import TruckLiftProcess
from algl_side_safety_package.workers.process_vision_truck_lift import VisionTruckLiftProcess
from algl_side_safety_package.workers.process_truck_bed_height import TruckBedHeightProcess
from rtg_common_package.lidar_utils import pc2_to_pcd, pc2_to_ndarray
from algl_side_safety_package.process_utils.points2img import Points2Img
from std_msgs.msg import Header
from collections import deque


class SideSafeNode(AlgorithmServiceNodeWithExceptionReporter):
    def __init__(self, cabin_det_queue: Queue, cabin_res_queue: Queue, camlidar_det_queue: Queue, lock_res_queue: Queue, 
                 lift_det_queue: Queue, lift_res_queue: Queue, vision_det_queue: Queue, vision_res_queue: Queue,
                 bed_height_det_queue: Queue, bed_height_res_queue: Queue):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(22))
        self.logger.info(f"Init SideSafeNode with device (name, id) list:\n{[(self.config.device_list[i].name, self.config.device_list[i].id ) for i in range(len(self.config.device_list))]}")
        
        # 车头检测结果队列 | 输入(img, cam_id, task) | 输出(40ft_cabin_left_state, 40ft_cabin_right_state, time)
        self.cabin_det_queue: Queue = cabin_det_queue 
        self.cabin_res_queue: Queue = cabin_res_queue
        self.camlidar_det_queue: Queue = camlidar_det_queue
        self.lock_res_queue: Queue = lock_res_queue
        self.lift_det_queue: Queue = lift_det_queue
        self.lift_res_queue: Queue = lift_res_queue
        # 视觉防吊起检测队列
        self.vision_det_queue: Queue = vision_det_queue
        self.vision_res_queue: Queue = vision_res_queue
        # 车板高度检测队列
        self.bed_height_det_queue: Queue = bed_height_det_queue
        self.bed_height_res_queue: Queue = bed_height_res_queue

        self.cabin_smash_c14_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.cabin_smash_c15_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.cabin_smash_c16_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.cabin_smash_c17_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险

        self.button_lock_res_c14_res: dict | Any = None
        self.button_lock_res_c15_res: dict | Any = None
        self.button_lock_res_c16_res: dict | Any = None
        self.button_lock_res_c17_res: dict | Any = None

        # PLC 状态参数
        self.plc_spreader_size: str | Any = None
        self.plc_hoist_height: float = 0.0
        self.plc_hoist_velocity: float = 0.0
        self.plc_trolley_pos: float = 0.0
        self.plc_spreader_landed: bool = False
        self.plc_spreader_locked: bool = False
        self.plc_spreader_unlocked: bool = False

        # 集卡检测参数
        self.region_has_truck: bool = False
        self.truck_direction: str = "none"  # left=左 right=右 none=未知
        self.truck_type: str = ""  # OTK = 外集卡 ITK = 内集卡 (识别结果)
        
        # 集卡防吊起相关状态
        # 箱高与阈值映射：2.6m箱 -> 4.5m, 2.9m箱 -> 4.8m, 空箱 -> 4.5m（默认）
        self.lift_detect_height_threshold: float = 4.5  # 当前防吊起检测高度阈值（米），根据箱高动态计算
        self.lift_res_dict = {
            6: None,  # (lifted, pts_roi, lift_height, counts)
            9: None,
        }
        self.anti_truck_lift_state: int = 0  # 0: 无防吊起风险 | 1: 有防吊起风险
        self.task_object_height: float = 2.6  # 箱高（米），默认2.6m
        self.task_action_type: int = 1  # 动作类型，1=park 2=抓箱 3=放箱
        self.task_truck_type: str = ""  # 集卡类型，ITK=内集卡，OTK=外集卡 (任务信息)
        
        # ========== 雷达防吊起：预热+两次检测 ==========
        # 每个雷达的检测次数：0=未检测(预热时为0)，1=已检测1次，2=已检测2次，3=完成
        self.lidar_detect_state: dict = {6: 0, 9: 0}
        # 每个雷达的正式检测结果列表（高度达标的检测才记录）
        self.lidar_detect_results: dict = {6: [], 9: []}
        
        # ========== 防吊起状态机 ==========
        # grab_state: 0=开锁(IDLE), 1=闭锁+着箱(LOCKED_LANDED), 2=闭锁+非着箱(检测状态)
        self.grab_state: int = 0
        # 车板高度检测相关状态
        self.bed_height_detected: bool = False  # 是否已检测过车板高度（两个雷达都完成）
        self.bed_height_triggered: dict = {6: False, 9: False}  # 每个雷达是否已触发检测
        self.bed_height_results: dict = {6: None, 9: None}  # {lidar_id: height_z}
        self.bed_height_diff_threshold: float = 0.2  # 高低差阈值（米），默认0.2m
        self.vision_lift_state: int = 0  # 视觉检测结果：0=安全，1=有风险
        self.lidar_lift_state: int = 0   # 雷达检测结果：0=安全，1=有风险
        # 视觉检测结果字典 {camera_id: (lifted, track_info)} - 只用C14和C17
        self.vision_res_dict = {
            25: None,  # C14
            28: None,  # C17
        }

        self.image_process = ImageProcess()
        self._init_exec_status_subscriber()
        self._init_truck_detect_subscriber()
        qos_profile_sensor_data.depth=1

        self.side_res_publisher: Publisher = self.create_publisher(
            msg_type=SideSafetyMsg,
            topic="/algl/SideSafetyMsg",
            qos_profile=qos_profile_sensor_data
        )

        # 锁钮参数生产者定时器（需要图片和点云融合数据）
        self.lock_button_producer_index = 0
        self.lock_button_producer_timer_group = MutuallyExclusiveCallbackGroup()
        self.lock_button_producer_timer = self.create_timer(
            timer_period_sec=0.1,
            callback=self._lock_button_producer_timer_callback,
            callback_group = self.lock_button_producer_timer_group
        )

        # 合并所有结果检查为一个定时器，任意有消息更新就发送
        self.all_res_checker = self.create_timer(0.1, self._timer_check_all_res)
        
        self.pt2img_convter = Points2Img()
        self.point_queue_dict = {
            14: deque(maxlen=10),
            15: deque(maxlen=10),
            16: deque(maxlen=10),
            17: deque(maxlen=10),
        }
        self.device_data_dict = {
            14: {
                    "camera_id": 25,
                    "img": np.ones((1440, 2560, 3), dtype=np.uint8) * 255,
                    "lidar_id": 6,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
            15: {
                    "camera_id": 26,
                    "img": np.ones((1440, 2560, 3), dtype=np.uint8) * 255,
                    "lidar_id": 7,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
            16: {
                    "camera_id": 27,
                    "img": np.ones((1440, 2560, 3), dtype=np.uint8) * 255,
                    "lidar_id": 8,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
            17: {
                    "camera_id": 28,
                    "img": np.ones((1440, 2560, 3), dtype=np.uint8) * 255,
                    "lidar_id": 9,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
        }
        self.point2img = None

    def _init_exec_status_subscriber(self, ):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.exec_status_subscriber = self.create_subscription(
            msg_type=ExecStatusMsg, 
            topic="/rtg/task_exec_status", 
            callback=self._exec_status_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

    def _exec_status_callback(self, msg: ExecStatusMsg):
        if msg is None:
            self.logger.warning(f"recv none ExecStatusMsg {str(msg)}")
        self.task_truck_type = msg.truck_type
        self.task_action_type = msg.action_type  # 动作类型，1=park 2=抓箱 3=放箱
        self.task_object_height = msg.object_height
    
    def _update_lift_detect_threshold(self):
        """根据闭锁高度更新防吊起检测高度阈值"""
        # 如果已闭锁，阈值为闭锁高度+0.3，上限为4.8m
        if self.plc_hoist_height > 0:
            self.lift_detect_height_threshold = min(self.plc_hoist_height + 0.3, 4.8)
        else:
            self.lift_detect_height_threshold = 4.5    
        self.logger.info(f"防吊起检测高度阈值更新为: {self.lift_detect_height_threshold:.3f}m")    

    def _init_truck_detect_subscriber(self, ):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.truck_detect_subscriber = self.create_subscription(
            msg_type=TruckDetectMsg, 
            topic="/algl/TruckDetectMsg", 
            callback=self._truck_detect_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

    def _truck_detect_callback(self, msg: TruckDetectMsg):
        self.region_has_truck = msg.region_has_truck
        self.truck_direction = msg.truck_direction.result
        self.truck_type = msg.truck_type.result  # 识别到的集卡类型

    def _is_otk_condition_met(self) -> bool:
        """
        检查防吊起的外集卡条件是否满足
        条件：识别到有集卡 + (识别到的非内集卡 or 任务集卡为非内集卡)
        """
        if not self.region_has_truck:
            return False
        
        # 识别到的是非内集卡
        detected_is_otk = (self.truck_type != "ITK" and self.truck_type != "")
        # 任务集卡为非内集卡
        task_is_otk = (self.task_truck_type != "ITK" and self.task_truck_type != "")
        
        return detected_is_otk or task_is_otk

    
    def _reset_lift_detect_states(self):
        """复位防吊起检测相关状态"""
        self._disable_vision_lift_and_reset()
        # 复位雷达检测状态和结果（设为0即可）
        self.lidar_detect_state = {6: 0, 9: 0}
        self.lidar_detect_results = {6: [], 9: []}
        self.lidar_lift_state = 0
        self.vision_lift_state = 0
    
    def _disable_vision_lift_and_reset(self):
        """重置视觉检测相关状态"""
        self.vision_lift_state = 0
        
        # 清空视觉检测结果
        for cam_id in self.vision_res_dict:
            self.vision_res_dict[cam_id] = None
        
        # 发送重置信号给视觉检测进程
        self._send_vision_reset_signal()
    
    def _send_vision_reset_signal(self):
        """发送重置信号给视觉检测进程"""
        for cam_id in [25, 28]:
            try:
                if self.vision_det_queue.qsize() < 4:
                    self.vision_det_queue.put((cam_id, None, True), timeout=0.05)
            except (Empty, Full):
                pass

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            if frame is None or frame.frame is None:
                return

            img = frame.frame
            map_id2key = {25:14, 26:15, 27:16, 28:17}
            self.device_data_dict[map_id2key[camera_id]]["img"] = img
            self.device_data_dict[map_id2key[camera_id]]["is_effective"] = True

            if self.plc_spreader_size is not None and self.plc_trolley_pos < 4.5:
                try:
                    if self.cabin_det_queue.qsize() > 2:
                        try:
                            self.cabin_det_queue.get_nowait()
                        except Empty:
                            pass
                    self.cabin_det_queue.put((img, camera_id, self.plc_spreader_size, self.truck_direction), timeout=0.1)
                except Full:
                    pass
            
            is_otk_condition = self._is_otk_condition_met()
            is_locked = self.plc_spreader_locked
            
            if not (is_otk_condition and is_locked):
                return
            
            # 视觉防吊起检测：持续检测模式（grab_state==2 表示检测状态）
            if self.grab_state == 2 and self.plc_trolley_pos < 1.5 and self.plc_hoist_height < 5.8:
                if camera_id in [25, 28]:
                    try:
                        if self.vision_det_queue.qsize() > 2:
                            try:
                                self.vision_det_queue.get_nowait()
                            except Empty:
                                pass
                        self.vision_det_queue.put((camera_id, img, False), timeout=0.05)
                    except Full:
                        pass
        except Exception:
            self.logger.error(traceback.format_exc())       

    def _plc_callback(self, msg: PlcMsg):
        try: 
            if msg is None:
                self.logger.warning("Received None PLC message")
                return
            
            # 读取PLC值
            self.plc_hoist_height = msg.hoist_height
            self.plc_hoist_velocity = msg.hoist_velocity 
            self.plc_trolley_pos = msg.trolley_pos
            self.plc_spreader_landed = msg.spreader_landed
            self.plc_spreader_locked = msg.spreader_lock
            self.plc_spreader_unlocked = msg.spreader_unlock

            if msg.spreader_20f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_20.value
            elif msg.spreader_40f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_40.value
            elif msg.spreader_45f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_45.value
            
            # ========== 状态机逻辑 ==========
            # grab_state: 0=IDLE, 1=闭锁+着箱, 2=检测状态
            old_state = self.grab_state
            
            # 开锁 或 退出检测范围 → 回到0
            if not self.plc_spreader_locked or self.plc_trolley_pos >= 1.5 or self.plc_hoist_height >= 5.8:
                self.grab_state = 0
                # 退出时重置车板高度检测状态
                self.bed_height_detected = False
                self.bed_height_triggered = {6: False, 9: False}
                self.bed_height_results = {6: None, 9: None}
            # 状态0时：闭锁+着箱 → 切到1
            elif self.grab_state == 0 and self.plc_spreader_locked and self.plc_spreader_landed:
                self._update_lift_detect_threshold()
                self.grab_state = 1
                # 进入状态1时，重置车板高度检测状态（只检测一次）
                self.bed_height_detected = False
                self.bed_height_triggered = {6: False, 9: False}
                self.bed_height_results = {6: None, 9: None}
            # 状态1时：闭锁+非着箱 → 切到2
            elif self.grab_state == 1 and self.plc_spreader_locked and not self.plc_spreader_landed:
                self.grab_state = 2
            
            # 状态变化时记录日志
            if old_state != self.grab_state:
                state_names = {0: "IDLE", 1: "闭锁+着箱", 2: "检测"}
                self.logger.info(f"[状态机] {state_names[old_state]} -> {state_names[self.grab_state]}")
                
                # 进入状态2时，初始化雷达检测状态（设为0即可）
                if self.grab_state == 2:
                    self.lidar_detect_state = {6: 0, 9: 0}
                    self.lidar_detect_results = {6: [], 9: []}
                    self.logger.info(f"[防吊起检测] 进入检测状态，当前高度: {self.plc_hoist_height:.3f}m，阈值: {self.lift_detect_height_threshold:.3f}m")
                
                # 从状态2退出时，重置检测状态
                if old_state == 2:
                    self._reset_lift_detect_states()
            
        except Exception as e:
            self.logger.error(traceback.format_exc())

    def _rtk_callback(self, msg):
        pass

    def _imu_callback(self, msg: ImuMsg, id: int):
        pass
   
    def _lidar_callback(self, msg: PointCloud2, id: int):
        try:              
            points_array = pc2_to_ndarray(msg)
            map_id2key = {6:14, 7:15, 8:16, 9:17}
            self.point_queue_dict[map_id2key[id]].append(points_array)
            
            all_points = np.vstack([np.asarray(pcd) for pcd in self.point_queue_dict[map_id2key[id]]])
            self.device_data_dict[map_id2key[id]]["pts"] = all_points
            self.device_data_dict[map_id2key[id]]["is_effective"] = True
            # self.logger.info(f"{self.plc_spreader_size} - {self.plc_trolley_pos} - {self.plc_hoist_height}")
            # ========== 模块前提条件判断（整个模块的前提，不满足直接return）==========
            # 40尺吊具，不需要用20尺那组相机做锁钮检测
            if self.plc_spreader_size is None or self.plc_spreader_size == SpreaderSizeEnum.SIZE_20.value:
                return
            # 吊具只在车道侧内检测
            if self.plc_trolley_pos >= 1.5:
                return
            # 高度限制
            if self.plc_hoist_height >= 5.8:
                return
            # self.logger.info(f"grab_state={self.grab_state}, {len(self.point_queue_dict[map_id2key[6]])}")
            # ========== 车板高度检测：在 grab_state==1 时检测一次 ==========
            if self.grab_state == 1 and not self.bed_height_detected and id in [6, 9]:
                # 检查该雷达是否已经触发过检测
                if not self.bed_height_triggered[id]:
                    # 检查点云队列是否有足够的帧数（至少5帧，推荐10帧）
                    point_queue_len = len(self.point_queue_dict[map_id2key[id]])
                    min_frames_required = 10  # 至少需要5帧点云
                    if point_queue_len < min_frames_required:
                        # 点云帧数不够，等待积累
                        return
                    
                    # 只检测6号和9号雷达，每个雷达只检测一次
                    try:
                        if self.bed_height_det_queue.qsize() > 2:
                            self.bed_height_det_queue.get(timeout=0.05)

                        # 获取矩阵配置和设备名称
                        lift_lidar_config = self.ALGL_CONFIG.LIFT_LIDAR_CONFIG.get(id)
                        if lift_lidar_config is None:
                            self.logger.warning(f"雷达{id} 没有 LIFT_LIDAR_CONFIG 配置")
                        else:
                            matrix_config = lift_lidar_config.EXTRINSIC
                            # 根据雷达ID确定设备名称
                            device_name_map = {6: "device6", 9: "device9"}
                            name = device_name_map[id]
                            device_name = "device_default"
                            ground_name = f"ground_{name}"
                            
                            # 获取RTG编号（从配置中获取，这里需要根据实际情况调整）
                            rtg = getattr(self.ALGL_CONFIG, "RTG_ID", "654")
                            
                            self.bed_height_det_queue.put(
                                (id, all_points, matrix_config, device_name, ground_name, name, rtg),
                                timeout=0.05
                            )
                            # 标记该雷达已触发检测
                            self.bed_height_triggered[id] = True
                            self.logger.info(f"[车板高度检测] 触发雷达{id}检测，点云帧数: {point_queue_len}")
                    except Empty:
                        pass
                    except Full:
                        pass
                    except Exception as e:
                        self.logger.error(f"[车板高度检测] 发送检测任务失败: {e}")
            
            # ========== 防吊起检测功能条件判断 ==========
            is_otk_condition = self._is_otk_condition_met()
            is_locked = self.plc_spreader_locked
            
            if not (is_otk_condition and is_locked):
                return
            
            # ========== 雷达防吊起检测：状态0=预热，1/2=正式检测，>=4=完成 ==========
            current_state = self.lidar_detect_state.get(id, 0)
            if current_state >= 4:
                return  # 已完成所有检测
            
            # 高低边判断：集卡向右时9号是高边，向左时6号是高边
            # 使用检测到的高低差阈值，如果没有检测到则使用默认值0.2m
            right_higher = (self.truck_direction != "left")
            higher_lidar_id = 9 if right_higher else 6
            height_diff_threshold = self.bed_height_diff_threshold if self.bed_height_detected else 0.2
            effective_threshold = self.lift_detect_height_threshold + (height_diff_threshold if id == higher_lidar_id else 0.0)
            
            is_in_detect_range = (self.plc_hoist_height >= effective_threshold) and \
                                 (self.plc_hoist_height < 5.8)
            
            # 状态0时是预热（不限高度），状态1/2时需要高度达标
            should_detect = (self.grab_state == 2) and (current_state == 0 or is_in_detect_range)
            
            if should_detect:
                try:
                    if self.lift_det_queue.qsize() > 2:
                        self.lift_det_queue.get(timeout=0.05)
                    self.lift_det_queue.put((id, points_array, self.plc_hoist_height), timeout=0.05)
                    self.lidar_detect_state[id] = current_state + 1  # 检测后+1
                    self.logger.info(f"[雷达防吊起] 雷达{id} 高度: {self.plc_hoist_height:.3f}m，阈值: {effective_threshold:.3f}m")
                except Empty:
                    pass
                except Full:
                    pass
            
        except Empty:
            pass
        except Full:
            pass
        except:
            self.logger.error(traceback.format_exc()) 

    def _timer_check_all_res(self, ):
        """合并检查所有结果，任意有消息更新就发送"""
        has_update = False
        
        # 1. 检查车头防砸检测结果
        try:
            if self.cabin_res_queue.qsize() > 0:
                cam_id, cabin_smash_state = self.cabin_res_queue.get(timeout=0.05)
                map_cam2state = {25:self.cabin_smash_c14_state, 26:self.cabin_smash_c15_state, 27:self.cabin_smash_c16_state, 28:self.cabin_smash_c17_state} 
                match cam_id:
                    case 25: self.cabin_smash_c14_state = cabin_smash_state
                    case 26: self.cabin_smash_c15_state = cabin_smash_state
                    case 27: self.cabin_smash_c16_state = cabin_smash_state
                    case 28: self.cabin_smash_c17_state = cabin_smash_state
                map_id2key = {25:14, 26:15, 27:16, 28:17}
                has_update = True
                if cabin_smash_state == 1:
                    self.logger.info(f"cam={cam_id} - cabin_smash_state={map_cam2state[cam_id]}")
        except Empty:
            pass
        except:
            self.logger.error(traceback.format_exc())
        
        # 2. 检查锁钮检测结果
        try:
            if self.lock_res_queue.qsize() > 0:
                (key_id, lock_res_item) = self.lock_res_queue.get(timeout=0.05)
                match key_id:
                    case 14: self.button_lock_res_c14_res=lock_res_item
                    case 15: self.button_lock_res_c15_res=lock_res_item
                    case 16: self.button_lock_res_c16_res=lock_res_item
                    case 17: self.button_lock_res_c17_res=lock_res_item
                has_update = True
        except Empty:
            pass
        except:
            self.logger.error(traceback.format_exc())
        
        # 3. 检查雷达防吊起检测结果（简化版：根据高度判断是否记录结果）
        try:
            queue_size = self.lift_res_queue.qsize()
            if queue_size > 0:
                try:
                    result = self.lift_res_queue.get(timeout=0.05)
                    lidar_id, lifted, pts_roi, lift_height, counts = result
                    self.lift_res_dict[lidar_id] = (lifted, pts_roi, lift_height, counts)
                    
                    try:
                        pts_count = pts_roi.shape[0] if pts_roi is not None else 0
                    except Exception:
                        pts_count = 0
                    
                    # 检测时的高度是否达到阈值（用检测时的高度 lift_height）
                    # 需要考虑高低边的阈值差异
                    # 使用检测到的高低差阈值，如果没有检测到则使用默认值0.2m
                    right_higher = (self.truck_direction != "left")
                    higher_lidar_id = 9 if right_higher else 6
                    height_diff_threshold = self.bed_height_diff_threshold if self.bed_height_detected else 0.2
                    effective_threshold = self.lift_detect_height_threshold + (height_diff_threshold if lidar_id == higher_lidar_id else 0.0)
                    is_valid_detect = (lift_height >= effective_threshold) and (lift_height < 5.8)
                    
                    if is_valid_detect:
                        # 高度达标，记录为正式检测结果
                        self.lidar_detect_results[lidar_id].append(lifted)
                        result_count = len(self.lidar_detect_results[lidar_id])
                        self.logger.info(f"[雷达防吊起检测] 雷达{lidar_id} 第{result_count}次正式检测: lifted={lifted}, height={lift_height:.3f}m")
                        
                        # 判断是否两次都未分离
                        results = self.lidar_detect_results[lidar_id]
                        if len(results) >= 2:
                            if all(r == 0 for r in results[-2:]):  # 最近两次都未分离
                                self.lidar_lift_state = 1
                                self.logger.warning(f"[雷达防吊起风险] 雷达{lidar_id}: 连续2次检测均未分离，确认有防吊起风险")
                            else:
                                # 有一次检测到分离，检查所有雷达
                                all_safe = True
                                for lid in [6, 9]:
                                    lid_results = self.lidar_detect_results.get(lid, [])
                                    if len(lid_results) >= 2 and all(r == 0 for r in lid_results[-2:]):
                                        all_safe = False
                                        break
                                if all_safe:
                                    self.lidar_lift_state = 0
                    else:
                        # 高度未达标，作为预热结果忽略
                        self.logger.info(f"[雷达防吊起检测] 雷达{lidar_id} 预热检测完成（高度: {lift_height:.3f}m < 阈值: {effective_threshold:.3f}m），结果忽略")
                    
                    print(f"[雷达防吊起检测] 雷达{lidar_id}: lifted={lifted}, height={lift_height:.3f}m, valid={is_valid_detect}, roi_pts={pts_count}")
                    has_update = True
                except Empty:
                    pass
                except Exception:
                    self.logger.error(f"获取雷达防吊起检测结果异常: {traceback.format_exc()}")
        except Empty:
            pass
        except:
            self.logger.error(traceback.format_exc())
        
        # 4. 检查车板高度检测结果
        try:
            if self.bed_height_res_queue.qsize() > 0:
                try:
                    lidar_id, success, height_z = self.bed_height_res_queue.get(timeout=0.05)
                    if success and height_z is not None:
                        self.bed_height_results[lidar_id] = height_z
                        self.logger.info(f"[车板高度检测] 雷达{lidar_id} 检测成功: height_z={height_z:.3f}m")
                        
                        # 检查是否两个雷达都检测完成
                        if self.bed_height_results[6] is not None and self.bed_height_results[9] is not None:
                            self.bed_height_detected = True
                            # 计算高低差
                            height_6 = self.bed_height_results[6]
                            height_9 = self.bed_height_results[9]
                            
                            # 根据检测结果判断高低边（z坐标更高的为高边）
                            detected_higher_lidar = 9 if height_9 > height_6 else 6
                            
                            # 根据集卡方向判断高低边
                            right_higher = (self.truck_direction != "left")
                            direction_higher_lidar = 9 if right_higher else 6
                            
                            # 判断检测结果和集卡方向是否一致
                            if detected_higher_lidar == direction_higher_lidar:
                                # 一致，使用检测到的高低差
                                if detected_higher_lidar == 9:
                                    # 9号是高边，6号是矮边
                                    height_diff = abs(height_9 - height_6)
                                else:
                                    # 6号是高边，9号是矮边
                                    height_diff = abs(height_6 - height_9)
                                
                                # 更新高低差阈值
                                # wpd add
                                if height_diff < 0.2:
                                    self.bed_height_diff_threshold = 0.2
                                else:
                                    self.bed_height_diff_threshold = height_diff
                                self.logger.info(f"[车板高度检测] 检测完成: 雷达6={height_6:.3f}m, 雷达9={height_9:.3f}m, 检测高边=雷达{detected_higher_lidar}, 方向高边=雷达{direction_higher_lidar}, 一致, 高低差={height_diff:.3f}m, 更新阈值={self.bed_height_diff_threshold:.3f}m")
                            else:
                                # 不一致，以集卡方向为主，使用默认值
                                default_threshold = 0.2
                                self.bed_height_diff_threshold = default_threshold
                                self.logger.warning(
                                    f"[车板高度检测] 检测结果与集卡方向不一致！"
                                    f" 雷达6={height_6:.3f}m, 雷达9={height_9:.3f}m, "
                                    f"检测高边=雷达{detected_higher_lidar}, 方向高边=雷达{direction_higher_lidar}, "
                                    f"以集卡方向为主，使用默认阈值={default_threshold:.3f}m"
                                )
                    else:
                        self.logger.warning(f"[车板高度检测] 雷达{lidar_id} 检测失败")
                    has_update = True
                except Empty:
                    pass
                except Exception as e:
                    self.logger.error(f"获取车板高度检测结果异常: {traceback.format_exc()}")
        except Empty:
            pass
        except:
            self.logger.error(traceback.format_exc())
        
        # 5. 检查视觉防吊起检测结果
        try:
            if self.vision_res_queue.qsize() > 0:
                try:
                    camera_id, lifted, track_info = self.vision_res_queue.get(timeout=0.05)
                    # 只处理C14(25)和C17(28)的结果
                    if camera_id in [25, 28]:
                        self.vision_res_dict[camera_id] = (lifted, track_info)
                        
                        # 视觉检测逻辑：如果有任何一个相机检测到风险，则判定有风险
                        if lifted == 0:  # 有风险
                            self.vision_lift_state = 1
                            triggered_ids = track_info.get("triggered_ids", [])
                            for t in triggered_ids:
                                self.logger.warning(
                                    f"[视觉防吊起风险] 相机{camera_id} 检测到风险: "
                                    f"ID={t['track_id']} 类别={t['class_name']} "
                                    f"位移={t['displacement']:.1f}px 当前位置={t['current_pos']} "
                                    f"Y范围={t['y_range']}"
                                )
                        else:
                            # 检查所有相机的结果，只有当所有相机都安全时才判定安全
                            all_safe = True
                            for cam_id, res in self.vision_res_dict.items():
                                if res is not None and res[0] == 0:
                                    all_safe = False
                                    break
                            if all_safe:
                                self.vision_lift_state = 0
                        
                        has_update = True
                except Empty:
                    pass
                except Exception as e:
                    self.logger.error(f"获取视觉防吊起检测结果异常: {traceback.format_exc()}")
        except Empty:
            pass
        except:
            self.logger.error(traceback.format_exc())
        
        # 5. 合并雷达和视觉检测结果，任意一个判断为风险则报警
        # 检查是否在检测状态（grab_state==2）
        if self.grab_state != 2:
            if self.anti_truck_lift_state == 1:
                self.anti_truck_lift_state = 0
                has_update = True
            # 只有检测状态非0时才需要重置（避免重复重置）
            if any(s != 0 for s in self.lidar_detect_state.values()):
                self._reset_lift_detect_states()
        else:
            # 合并检测结果：任意一个检测到风险就报警
            prev_anti_truck_lift_state = self.anti_truck_lift_state
            if self.lidar_lift_state == 1 or self.vision_lift_state == 1:
                self.anti_truck_lift_state = 1
                # 记录是哪个触发的
                trigger_source = []
                if self.lidar_lift_state == 1:
                    trigger_source.append("雷达")
                if self.vision_lift_state == 1:
                    trigger_source.append("视觉")
                if prev_anti_truck_lift_state != self.anti_truck_lift_state:
                    self.logger.warning(f"[防吊起风险] 触发来源: {', '.join(trigger_source)}")
                    has_update = True
            else:
                self.anti_truck_lift_state = 0
                if prev_anti_truck_lift_state != self.anti_truck_lift_state:
                    has_update = True
        
        # 任意有消息更新就发送所有key_id的消息
        if has_update:
            for key_id in [14, 15, 16, 17]:
                self._send_node_res(key_id)    

    def _send_node_res(self, key_id: int, ):
        msg = SideSafetyMsg()
        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"SideSafeMsg_{key_id}"
        msg.header = msg_header
        match key_id:
            case 14: 
                msg.anti_truck_canbin_smash = self.cabin_smash_c14_state
                setattr(msg, 'container_lock', self._build_cntr_lock_result(key_id))
            case 15: 
                msg.anti_truck_canbin_smash = self.cabin_smash_c15_state
                setattr(msg, 'container_lock', self._build_cntr_lock_result(key_id))
            case 16: 
                msg.anti_truck_canbin_smash = self.cabin_smash_c16_state 
                setattr(msg, 'container_lock', self._build_cntr_lock_result(key_id))
            case 17: 
                msg.anti_truck_canbin_smash = self.cabin_smash_c17_state   
                setattr(msg, 'container_lock', self._build_cntr_lock_result(key_id))
            case _:  
                msg.anti_truck_canbin_smash = 0  
        
        # 设置防吊起状态
        msg.anti_truck_lift = self.anti_truck_lift_state
        
        # 报防吊起的时候，记录触发来源和详细信息
        if msg.anti_truck_lift == 1:
            trigger_sources = []
            # 雷达检测结果
            if self.lidar_lift_state == 1:
                unlifted_lidars = []
                for lid in [6, 9]:
                    res = self.lift_res_dict.get(lid)
                    if res is not None and res[0] == 0:
                        unlifted_lidars.append(lid)
                if unlifted_lidars:
                    trigger_sources.append(f"雷达(未分离雷达: {unlifted_lidars})")
            # 视觉检测结果
            if self.vision_lift_state == 1:
                triggered_cameras = []
                for cam_id, res in self.vision_res_dict.items():
                    if res is not None and res[0] == 0:
                        triggered_cameras.append(cam_id)
                if triggered_cameras:
                    trigger_sources.append(f"视觉(触发相机: {triggered_cameras})")
            
            if trigger_sources:
                self.logger.warning(f"[集卡防吊起] 触发来源: {', '.join(trigger_sources)}")
        
        msg.res_key = str(key_id)
        self.side_res_publisher.publish(msg)

    def _build_cntr_lock_result(self, key_id) -> RecognizeResult:
        image_data_list = []
        result = RecognizeResult()
        result.item = 'container_lock'
        match key_id:
            case 14: res_dict = self.button_lock_res_c14_res
            case 15: res_dict = self.button_lock_res_c15_res
            case 16: res_dict = self.button_lock_res_c16_res
            case 17: res_dict = self.button_lock_res_c17_res
            case _ : res_dict = None
        if res_dict is None:
            result.state = 0
            result.confident = 0.0
            result.result = "0"            
        else:
            if res_dict['images']['image']:
                image_data = ImageData()
                image_data.image = res_dict['images']['image']
                image_data.datetime = res_dict['images']['datetime']
                image_data_list.append(image_data)
            result.state = res_dict['state']
            result.confident = res_dict['confident']
            result.result = res_dict['result']
            result.images = image_data_list

        return result

    def _lock_button_producer_timer_callback(self):
        try: 
            # 1. 设备回调数据准备好才处理
            effective_device_keys = [key for key, data in self.device_data_dict.items() if data["is_effective"]]
            if len(effective_device_keys) == 0:
                return
            
            # 2. 吊具尺寸判断，此节点只处理40ft及以上尺寸
            if self.plc_spreader_size is None or self.plc_spreader_size == SpreaderSizeEnum.SIZE_20.value:
                return

            # 3. 只有内集卡才会装箱底锁钮（先用作业任务信息里的集卡类型 ExecStatusMsg.truck_type）
            # if self.task_truck_type != "ITK":
            #     return
            
            # 4. 快要抓到集装箱时进行，车道侧（起升高度<5.5m，小车位置<1.5m） | 吊具带箱（有着箱或者闭锁信号）
            if not ((self.plc_trolley_pos < 1.5) and (self.plc_hoist_height < 5.5) and \
                    (self.plc_spreader_landed or self.plc_spreader_locked)):
                return

            # 5. 轮询处理每个有效设备数据，每次最多处理两个设备，避免一次性处理所有设备数据导致阻塞过久
            max_handle_num = 1
            if len(effective_device_keys) > 1:
                max_handle_num = 2

            for _ in range(max_handle_num):
                try: 
                    device_key = effective_device_keys[self.lock_button_producer_index]
                    device_data = self.device_data_dict[device_key]

                    if self.camlidar_det_queue.qsize() > 2:
                        self.camlidar_det_queue.get_nowait()
                    self.camlidar_det_queue.put((device_key, device_data["camera_id"], device_data["img"], device_data["pts"]), timeout=0.01)
                finally:
                    self.lock_button_producer_index += 1
                    if self.lock_button_producer_index >= len(effective_device_keys):
                        self.lock_button_producer_index = 0
        except Empty:
            pass
        except Full:
            pass
        except Exception as e:
            self.logger.error(traceback.format_exc())

def main(args=None):
    import multiprocessing
    multiprocessing.set_start_method('spawn')

    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("SideSafeNode")

    cabin_det_queue = multiprocessing.Queue(maxsize=4)
    cabin_res_queue = multiprocessing.Queue(maxsize=4)

    camlidar_det_queue = multiprocessing.Queue(maxsize=4)
    lock_res_queue = multiprocessing.Queue(maxsize=4)

    lift_det_queue = multiprocessing.Queue(maxsize=4)
    lift_res_queue = multiprocessing.Queue(maxsize=4)

    # 视觉防吊起检测队列
    vision_det_queue = multiprocessing.Queue(maxsize=4)
    vision_res_queue = multiprocessing.Queue(maxsize=4)

    # 车板高度检测队列
    bed_height_det_queue = multiprocessing.Queue(maxsize=4)
    bed_height_res_queue = multiprocessing.Queue(maxsize=4)

    cabin_det_worker = SideTruckCabinSmashProcess(input_queue=cabin_det_queue, output_queue=cabin_res_queue,)
    cabin_det_worker.start()

    side_safe_woker = SideSafeProcess(input_queue=camlidar_det_queue, lock_res_queue=lock_res_queue)
    side_safe_woker.start()

    truck_lift_worker = TruckLiftProcess(input_queue=lift_det_queue, lift_res_queue=lift_res_queue)
    truck_lift_worker.start()

    # 启动视觉防吊起检测进程
    vision_lift_worker = VisionTruckLiftProcess(input_queue=vision_det_queue, vision_res_queue=vision_res_queue)
    vision_lift_worker.start()

    # 启动车板高度检测进程
    bed_height_worker = TruckBedHeightProcess(input_queue=bed_height_det_queue, output_queue=bed_height_res_queue)
    bed_height_worker.start()

    side_40ft_detect_node = SideSafeNode(
        cabin_det_queue=cabin_det_queue, 
        cabin_res_queue=cabin_res_queue, 
        camlidar_det_queue=camlidar_det_queue,
        lock_res_queue=lock_res_queue,
        lift_det_queue=lift_det_queue,
        lift_res_queue=lift_res_queue,
        vision_det_queue=vision_det_queue,
        vision_res_queue=vision_res_queue,
        bed_height_det_queue=bed_height_det_queue,
        bed_height_res_queue=bed_height_res_queue
    )

    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(side_40ft_detect_node, freq=0.02, spin_interval=0)

    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"imu_anti_smash_node 异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        try:
            side_40ft_detect_node.destroy_node()

            cabin_det_queue.close()
            cabin_det_queue.cancel_join_thread()
            cabin_res_queue.close()
            cabin_res_queue.cancel_join_thread()

            camlidar_det_queue.close()
            camlidar_det_queue.cancel_join_thread()
            lock_res_queue.close()
            lock_res_queue.cancel_join_thread()

            lift_det_queue.close()
            lift_det_queue.cancel_join_thread()
            lift_res_queue.close()
            lift_res_queue.cancel_join_thread()

            vision_det_queue.close()
            vision_det_queue.cancel_join_thread()
            vision_res_queue.close()
            vision_res_queue.cancel_join_thread()

            bed_height_det_queue.close()
            bed_height_det_queue.cancel_join_thread()
            bed_height_res_queue.close()
            bed_height_res_queue.cancel_join_thread()

            if cabin_det_worker.is_alive():
                cabin_det_worker.join()
                cabin_det_worker.kill()
            if side_safe_woker.is_alive():
                side_safe_woker.join()
                side_safe_woker.kill()
            if truck_lift_worker.is_alive():
                truck_lift_worker.join()
                truck_lift_worker.kill()    
            if vision_lift_worker.is_alive():
                vision_lift_worker.join()
                vision_lift_worker.kill()
            if bed_height_worker.is_alive():
                bed_height_worker.join()
                bed_height_worker.kill()
                
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e} \n StackTrace: {traceback.format_exc()}")
        
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()    
