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
from rtg_common_package.lidar_utils import pc2_to_pcd, pc2_to_ndarray
from algl_side_safety_package.process_utils.points2img import Points2Img
from std_msgs.msg import Header
from collections import deque


class SideSafeNode(AlgorithmServiceNodeWithExceptionReporter):
    def __init__(self, cabin_det_queue: Queue, cabin_res_queue: Queue, camlidar_det_queue: Queue, lock_res_queue: Queue, 
                 lift_det_queue: Queue, lift_res_queue: Queue, vision_det_queue: Queue, vision_res_queue: Queue):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(21))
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
        self.task_truck_type: str = ""  # 任务集卡类型
        
        # 集卡防吊起相关状态
        # 箱高与阈值映射：2.6m箱 -> 4.5m, 2.9m箱 -> 4.8m, 空箱 -> 4.5m（默认）
        self.lift_detect_height_threshold: float = 4.5  # 当前防吊起检测高度阈值（米），根据箱高动态计算
        self.lift_res_dict = {
            7: None,  # (lifted, pts_roi, lift_height, counts) - 20ft中间两个雷达
            8: None,
        }
        self.anti_truck_lift_state: int = 0  # 0: 无防吊起风险 | 1: 有防吊起风险
        self.task_object_height: float = 2.6  # 箱高（米），默认2.6m
        self.task_action_type: int = 1  # 动作类型，1=park 2=抓箱 3=放箱
        
        # 记录已触发检测的雷达ID集合（确保所有雷达都检测一次）
        self.lift_detect_triggered_lidars: set = set()  # 已触发检测的雷达ID集合
        # 是否在检测区内的标志
        self.is_in_detect_range: bool = False  # 是否在检测区内（阈值 <= 高度 < 5.8）
        # 单次检测标志（从检测区外进入检测区内时设置为True）
        self.need_detect_anti_lift: bool = False  # 是否需要单次检测
        
        # ========== 防吊起状态机 ==========
        # grab_state: 0=开锁(IDLE), 1=闭锁+着箱(LOCKED_LANDED), 2=闭锁+非着箱(检测状态)
        self.grab_state: int = 0
        self.vision_lift_state: int = 0  # 视觉检测结果：0=安全，1=有风险
        self.lidar_lift_state: int = 0   # 雷达检测结果：0=安全，1=有风险
        # 视觉检测结果字典 {camera_id: (lifted, track_info)} - 20ft只用C15和C16
        self.vision_res_dict = {
            26: None,  # C15
            27: None,  # C16
        }
        
        # debug模式标志
        self.debug_mode: bool = self.ALGL_CONFIG.DEBUG if hasattr(self, 'ALGL_CONFIG') and hasattr(self.ALGL_CONFIG, 'DEBUG') else False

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
        # 20ft设备数据字典 - 使用中间两个雷达7和8，对应相机C15(26)和C16(27)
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
                    "lidar_id": 7,  # 20ft防吊起用这个雷达
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
            16: {
                    "camera_id": 27,
                    "img": np.ones((1440, 2560, 3), dtype=np.uint8) * 255,
                    "lidar_id": 8,  # 20ft防吊起用这个雷达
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
            return
        self.task_truck_type = msg.truck_type  # 任务集卡类型
        self.task_action_type = msg.action_type  # 动作类型，1=park 2=抓箱 3=放箱
        prev_object_height = self.task_object_height
        self.task_object_height = msg.object_height
        
    def _update_lift_detect_threshold(self):
        """根据箱高和闭锁高度更新防吊起检测高度阈值"""
        # 如果已闭锁，阈值为闭锁高度+0.3，上限为5.8m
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
        #零时设置成有集卡，外集卡，向右
        self.region_has_truck = True      
        self.truck_type = "OTK"           
        self.truck_direction = "right"    
        # self.region_has_truck = msg.region_has_truck
        # self.truck_direction = msg.truck_direction.result
        # self.truck_type = msg.truck_type.result  # 识别到的集卡类型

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

    def _reset_all_lift_states(self):
        """复位所有防吊起相关状态"""
        self.grab_state = 0
        
        # 复位检测状态
        self.anti_truck_lift_state = 0
        self.lidar_lift_state = 0
        self.vision_lift_state = 0
        
        # 复位雷达检测相关
        self.lift_detect_triggered_lidars.clear()
        self.need_detect_anti_lift = False
        self.lift_res_dict = {7: None, 8: None}
        
        # 清空视觉检测结果
        for cam_id in self.vision_res_dict:
            self.vision_res_dict[cam_id] = None
        
        # 发送重置信号给视觉检测进程
        self._send_vision_reset_signal()
        
        self.logger.info("[防吊起] 所有防吊起状态已复位")
    
    def _disable_vision_lift_and_reset(self):
        """重置视觉检测相关状态"""
        self.vision_lift_state = 0
        
        # 清空视觉检测结果
        for cam_id in self.vision_res_dict:
            self.vision_res_dict[cam_id] = None
        
        # 发送重置信号给视觉检测进程
        self._send_vision_reset_signal()
    
    def _send_vision_reset_signal(self):
        """发送重置信号给视觉检测进程 - 20ft使用C15和C16"""
        for cam_id in [26, 27]:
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
            
            # 视觉防吊起检测：持续检测模式（grab_state==2 表示检测状态）- 20ft使用C15和C16
            if self.grab_state == 2 and self.plc_trolley_pos < 1.5 and self.plc_hoist_height < 5.8:
                if camera_id in [26, 27]:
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
            
            # ========== 防吊起状态机前提条件 ==========
            # 外集卡 + 车道侧 + 20ft尺寸，不满足直接return
            is_otk = self._is_otk_condition_met()
            is_lane_side = self.plc_trolley_pos < 1.5
            is_20ft = self.plc_spreader_size == SpreaderSizeEnum.SIZE_20.value
            if not (is_otk and is_lane_side and is_20ft):
                # 不满足条件，如果状态不为0则复位
                if self.grab_state != 0:
                    self._reset_grab_state_to_idle()
                return
            
            # ========== 防吊起状态机逻辑 ==========
            # grab_state: 0=IDLE, 1=闭锁+着箱, 2=检测状态
            old_state = self.grab_state
            
            # 状态2时：收到着箱信号 → 执行完整复位流程
            if self.grab_state == 2 and self.plc_spreader_landed:
                self._reset_grab_state_to_idle()
            # 开锁 或 退出高度范围 → 回到0
            elif not self.plc_spreader_locked or self.plc_hoist_height >= 5.8:
                self.grab_state = 0
            # 状态0时：闭锁+着箱 → 切到1
            elif self.grab_state == 0 and self.plc_spreader_locked and self.plc_spreader_landed:
                self._update_lift_detect_threshold()
                self.grab_state = 1
            # 状态1时：闭锁+非着箱 → 切到2
            elif self.grab_state == 1 and self.plc_spreader_locked and not self.plc_spreader_landed:
                self.grab_state = 2
            
            # 状态变化时记录日志
            if old_state != self.grab_state:
                state_names = {0: "IDLE", 1: "闭锁+着箱", 2: "检测"}
                self.logger.info(f"[状态机] {state_names[old_state]} -> {state_names[self.grab_state]}")
                
                # 进入状态2时，触发单次检测
                if self.grab_state == 2:
                    self.need_detect_anti_lift = True
                    self.lift_detect_triggered_lidars.clear()
                    self.logger.info(f"[防吊起检测] 进入检测状态，触发单次检测，当前高度: {self.plc_hoist_height:.3f}m")
                
                # 从状态2退出时，重置检测状态
                if old_state == 2:
                    self._disable_vision_lift_and_reset()
                    self.need_detect_anti_lift = False
                    self.lift_detect_triggered_lidars.clear()
        except Exception as e:
            self.logger.error(traceback.format_exc())
    
    def _reset_grab_state_to_idle(self):
        """复位状态机到IDLE"""
        old_state = self.grab_state
        self.grab_state = 0
        state_names = {0: "IDLE", 1: "闭锁+着箱", 2: "检测"}
        self.logger.info(f"[状态机] {state_names[old_state]} -> IDLE")
        
        # 如果从检测状态退出，执行复位操作
        if old_state == 2:
            self._disable_vision_lift_and_reset()
            self.need_detect_anti_lift = False
            self.lift_detect_triggered_lidars.clear()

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

            # ========== 模块前提条件判断（整个模块的前提，不满足直接return）==========
            # 20尺吊具，不需要用40尺那组相机做锁钮检测
            if self.plc_spreader_size is None or self.plc_spreader_size != SpreaderSizeEnum.SIZE_20.value:
                return
            # 吊具只在车道侧内检测
            if self.plc_trolley_pos >= 1.5:
                return
            # 高度限制
            if self.plc_hoist_height >= 5.8:
                return
            
            # # ========== 临时屏蔽雷达防吊起检测，先测试视觉 ==========
            # # TODO: 正式上线时移除此屏蔽
            # return
            
            # ========== 防吊起检测功能条件判断（雷达检测）==========
            # 条件：识别到有集卡 + (识别到的非内集卡 or 任务集卡为非内集卡) + 闭锁
            is_otk_condition = self._is_otk_condition_met()
            is_locked = self.plc_spreader_locked
            
            # 如果不满足防吊起功能条件，清空检测触发标志并返回
            if not (is_otk_condition and is_locked):
                self.lift_detect_triggered_lidars.clear()
                return
            
            # ========== 防吊起检测逻辑（雷达部分）- 单次检测模式 ==========
            # 20ft中间两个雷达（7号和8号）也需要判断高低边
            # 按集卡方向区分"更高的雷达"，其检测区下限在原阈值基础上 +0.1m（20ft比40ft少0.1m）
            # 集卡方向向右：8号更高；向左：7号更高；无结果/异常：默认向右（8号更高）
            right_higher = (self.truck_direction != "left")
            higher_lidar_id = 8 if right_higher else 7
            effective_threshold = self.lift_detect_height_threshold + (0.15 if id == higher_lidar_id else 0.0)
            in_effective_range = (self.plc_hoist_height >= effective_threshold) and (self.plc_hoist_height < 5.8)
            
            # 只有在状态2（检测状态）+ 有效检测区内 + 需要单次检测 + 该雷达未触发过 才检测
            should_detect = (self.grab_state == 2) and in_effective_range and self.need_detect_anti_lift and (id not in self.lift_detect_triggered_lidars)
            
            if should_detect:
                try:
                    if self.lift_det_queue.qsize() > 2:
                        self.lift_det_queue.get(timeout=0.05)
                    self.lift_det_queue.put((id, points_array, self.plc_hoist_height), timeout=0.05)
                    self.lift_detect_triggered_lidars.add(id)  # 标记该雷达已触发检测
                    # 如果所有雷达都已触发检测（20ft是7号和8号），清除单次检测标志
                    if len(self.lift_detect_triggered_lidars) >= 2: 
                        self.need_detect_anti_lift = False
                    self.logger.info(f"[防吊起检测] 雷达{id}触发检测，高度: {self.plc_hoist_height:.3f}m，已触发雷达: {self.lift_detect_triggered_lidars}")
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
        
        # 3. 检查雷达防吊起检测结果
        try:
            queue_size = self.lift_res_queue.qsize()
            if queue_size > 0:
                try:
                    result = self.lift_res_queue.get(timeout=0.05)
                    lidar_id, lifted, pts_roi, lift_height, counts = result
                    self.lift_res_dict[lidar_id] = (lifted, pts_roi, lift_height, counts)
                    
                    try:
                        pts_count = pts_roi.shape[0] if pts_roi is not None else 0
                    except Exception as e:
                        pts_count = 0
                    
                    print(f"[雷达防吊起检测] 雷达{lidar_id}: lifted={lifted}, height={lift_height:.3f}m, roi_pts={pts_count}")
                except Empty:
                    pass
                except Exception as e:
                    self.logger.error(f"获取雷达防吊起检测结果异常: {traceback.format_exc()}")
                
                # 雷达检测业务逻辑：根据当前状态判断是否有防吊起风险
                is_in_detect_range = (self.plc_hoist_height >= self.lift_detect_height_threshold) and \
                                     (self.plc_hoist_height < 5.8)
                
                if is_in_detect_range:
                    # 20ft中间两个雷达（7号和8号）也需要判断高低边
                    right_higher = (self.truck_direction != "left")
                    lower_lidar_id = 7 if right_higher else 8  # 20ft矮边雷达ID
                    
                    # 高度分段判断（20ft高边阈值+0.1m）
                    height_above_threshold = self.plc_hoist_height - self.lift_detect_height_threshold
                    if height_above_threshold < 0.1:  # 20ft只需+0.1m
                        need_check_both = False
                    else:
                        need_check_both = True
                    
                    if need_check_both:
                        if lifted == 0:
                            self.lidar_lift_state = 1
                            self.logger.warning(f"[雷达防吊起风险] 雷达{lidar_id}: 在阈值范围内检测到未分离，判定有防吊起风险")
                        else:
                            all_lifted = True
                            for lid in [7, 8]:  # 20ft只检查7号和8号
                                if self.lift_res_dict[lid] is not None:
                                    if self.lift_res_dict[lid][0] == 0:
                                        all_lifted = False
                                        break
                            
                            if all_lifted:
                                self.lidar_lift_state = 0
                                self.logger.info(f"[雷达防吊起风险] 所有雷达均检测到分离，判定无防吊起风险")
                    else:
                        if lidar_id == lower_lidar_id:
                            if lifted == 0:
                                self.lidar_lift_state = 1
                                self.logger.warning(f"[雷达防吊起风险] 雷达{lidar_id}: 在阈值范围内检测到未分离，判定有防吊起风险")
                            else:
                                self.lidar_lift_state = 0
                else:
                    self.lidar_lift_state = 0
                
                has_update = True
        except Empty:
            pass
        except:
            self.logger.error(traceback.format_exc())
        
        # 4. 检查视觉防吊起检测结果
        try:
            if self.vision_res_queue.qsize() > 0:
                try:
                    camera_id, lifted, track_info = self.vision_res_queue.get(timeout=0.05)
                    # 只处理C15(26)和C16(27)的结果 - 20ft
                    if camera_id in [26, 27]:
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
            self.lift_detect_triggered_lidars.clear()
            self.lidar_lift_state = 0
            self.vision_lift_state = 0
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
            # 雷达检测结果 - 20ft检查7号和8号
            if self.lidar_lift_state == 1:
                unlifted_lidars = []
                for lid in [7, 8]:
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
            
            # 2. 吊具尺寸判断，此节点只处理20ft尺寸
            if self.plc_spreader_size is None or self.plc_spreader_size != SpreaderSizeEnum.SIZE_20.value:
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

    cabin_det_worker = SideTruckCabinSmashProcess(input_queue=cabin_det_queue, output_queue=cabin_res_queue,)
    cabin_det_worker.start()

    side_safe_woker = SideSafeProcess(input_queue=camlidar_det_queue, lock_res_queue=lock_res_queue)
    side_safe_woker.start()

    truck_lift_worker = TruckLiftProcess(input_queue=lift_det_queue, lift_res_queue=lift_res_queue)
    truck_lift_worker.start()

    # 启动视觉防吊起检测进程
    vision_lift_worker = VisionTruckLiftProcess(input_queue=vision_det_queue, vision_res_queue=vision_res_queue)
    vision_lift_worker.start()

    side_20ft_detect_node = SideSafeNode(
        cabin_det_queue=cabin_det_queue, 
        cabin_res_queue=cabin_res_queue, 
        camlidar_det_queue=camlidar_det_queue,
        lock_res_queue=lock_res_queue,
        lift_det_queue=lift_det_queue,
        lift_res_queue=lift_res_queue,
        vision_det_queue=vision_det_queue,
        vision_res_queue=vision_res_queue
    )

    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(side_20ft_detect_node, freq=0.02, spin_interval=0)

    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"imu_anti_smash_node 异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        try:
            side_20ft_detect_node.destroy_node()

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
                
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e} \n StackTrace: {traceback.format_exc()}")
        
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()    
