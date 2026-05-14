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
from rtg_common_package.lidar_utils import pc2_to_pcd, pc2_to_ndarray
from algl_side_safety_package.process_utils.points2img import Points2Img
from std_msgs.msg import Header
from collections import deque
import cv2

class SideSafeNode(AlgorithmServiceNodeWithExceptionReporter):
    def __init__(self, cabin_det_queue: Queue, cabin_res_queue: Queue, camlidar_det_queue: Queue, lock_res_queue: Queue, lift_det_queue: Queue, lift_res_queue: Queue):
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

        self.cabin_smash_c14_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.cabin_smash_c15_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.cabin_smash_c16_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.cabin_smash_c17_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险

        self.button_lock_res_c14_res: dict | Any = None
        self.button_lock_res_c15_res: dict | Any = None
        self.button_lock_res_c16_res: dict | Any = None
        self.button_lock_res_c17_res: dict | Any = None

        self.plc_spreader_size: str | Any = None
        self.plc_hoist_height: float = 20.0
        self.plc_hoist_velocity: float = 0.0
        self.plc_trolley_pos: float = 5.0
        self.plc_spreader_landed: bool = False
        self.plc_spreader_locked: bool = False
        self.plc_spreader_unlocked: bool = True

        self.region_has_truck: bool = False
        self.truck_direction: str = "right" # left=左 right=右 none=未知 电气房侧面向动力房侧
        self.truck_type: str = "" # OTK = 内集卡 ITK =外集卡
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
        self.task_truck_type: str = ""  # 集卡类型，ITK=内集卡，OTK=外集卡
        
        
        self.debug_mode: bool = self.ALGL_CONFIG.DEBUG
        
        # 闭锁相关状态（产品经理实际意思是开闭锁，不是着箱）
        self.locked_height: float = 0.0  # 闭锁时的吊具高度（米），0表示未闭锁
        # 非debug模式下，记录已触发检测的雷达ID集合（确保所有雷达都检测一次）
        self.lift_detect_triggered_lidars: set = set()  # 已触发检测的雷达ID集合
        # 是否在检测区内的标志
        self.is_in_detect_range: bool = False  # 是否在检测区内（阈值 <= 高度 < 5.8）
        # 单次检测标志（非debug模式用，从检测区外进入检测区内时设置为True）
        self.need_detect_anti_lift: bool = False  # 是否需要单次检测（非debug模式）

        self.image_process = ImageProcess()
        self._init_exec_status_subscriber()
        self._init_truck_detect_subscriber()
        # 初始化时根据默认箱高设置阈值
        self._update_lift_detect_threshold()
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
                    "img": np.ones((1440, 2560, 3), dtype=np.int8) * 255,
                    "lidar_id": 6,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
            15: {
                    "camera_id": 26,
                    "img": np.ones((1440, 2560, 3), dtype=np.int8) * 255,
                    "lidar_id": 7,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
            16: {
                    "camera_id": 27,
                    "img": np.ones((1440, 2560, 3), dtype=np.int8) * 255,
                    "lidar_id": 8,
                    "pts": np.empty((0, 3)),
                    "is_effective": False
                },
            17: {
                    "camera_id": 28,
                    "img": np.ones((1440, 2560, 3), dtype=np.int8) * 255,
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
        prev_object_height = self.task_object_height
        self.task_object_height = msg.object_height
        
        # 箱高变化时，重新计算防吊起检测高度阈值
        if prev_object_height != self.task_object_height:
            self._update_lift_detect_threshold()
            self.logger.info(f"箱高变化: {prev_object_height:.2f}m -> {self.task_object_height:.2f}m, 防吊起阈值更新为: {self.lift_detect_height_threshold:.2f}m")
    
    def _update_lift_detect_threshold(self):
        """根据箱高和闭锁高度更新防吊起检测高度阈值"""
        # 如果已闭锁，阈值为闭锁高度+0.3，上限为5.8m
        if self.locked_height > 0:
            self.lift_detect_height_threshold = min(self.locked_height + 0.3, 5.8)
        else:
            # 未闭锁时，根据箱高计算默认阈值
            # 箱高只有2.6m、2.9m和空箱三种情况
            if abs(self.task_object_height - 2.9) < 0.1:  # 2.9m箱
                self.lift_detect_height_threshold = 4.8
            elif abs(self.task_object_height - 2.6) < 0.1:  # 2.6m箱
                self.lift_detect_height_threshold = 4.5
            else:  # 空箱或其他情况，默认使用2.6m箱的阈值
                self.lift_detect_height_threshold = 4.5    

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
        self.truck_type = msg.truck_type.result

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            if frame is None or frame.frame is None:
                return

            # 吊具低于10.5米且下降，或低于7.5米且不升高时，侧面判断危险区域是否有防砸
            task = "cabin_det"
            # if (self.plc_hoist_height < 10.5 and self.plc_hoist_velocity < 0.0) or \
            #     (self.plc_hoist_height < 7.5 and self.plc_hoist_velocity <= 0.0):
            # if self.plc_trolley_pos < 1.5:
            # img = self.image_process.rectify_frame(frame.frame, str(camera_id))
            img = frame.frame
            map_id2key = {25:14, 26:15, 27:16, 28:17}
            self.device_data_dict[map_id2key[camera_id]]["img"] = img
            self.device_data_dict[map_id2key[camera_id]]["is_effective"] = True

            # self.logger.info(f"cabin_det_input_queue= {self.cabin_det_queue.qsize()}")
            if self.plc_spreader_size is not None and self.plc_trolley_pos < 4.5:
                if self.cabin_det_queue.qsize() > 2:
                    self.cabin_det_queue.get(timeout=0.05)
                # TODO 最好要保证两个相机取的都是最近的图片
                self.cabin_det_queue.put((img, camera_id, self.plc_spreader_size, self.truck_direction), timeout=0.1)

            task = "lock_det"
            # 在车道侧视野范围内 / 吊具着箱或者闭锁 
            # if (self.plc_trolley_pos < 1.5) and (self.plc_hoist_height < 5.8) and \
            #     (self.plc_spreader_landed or self.plc_spreader_locked):
            #     pass 

            task = "anti_lift"



        except Empty:
            task = ""
        except:
            self.logger.error(traceback.format_exc())       

    def _plc_callback(self, msg: PlcMsg):
        try: 
            # self.plc_info = plc_utils.ros_to_zmq(msg)
            if msg is None:
                self.logger.warning("Received None PLC message")
                return
            prev_hoist_height = self.plc_hoist_height
            self.plc_hoist_height = msg.hoist_height
            self.plc_hoist_velocity = msg.hoist_velocity 
            self.plc_trolley_pos = msg.trolley_pos
            prev_spreader_locked = self.plc_spreader_locked  # 只在状态变化时使用，不需要放在self里
            self.plc_spreader_landed = msg.spreader_landed
            self.plc_spreader_locked = msg.spreader_lock
            self.plc_spreader_unlocked = msg.spreader_unlock

            if msg.spreader_20f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_20.value
            elif msg.spreader_40f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_40.value
            elif msg.spreader_45f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_45.value
            
            # 检测闭锁信号变化：从False变为True时记录闭锁高度（状态改变）
            if not prev_spreader_locked and self.plc_spreader_locked:
                self.locked_height = self.plc_hoist_height
                self.lift_detect_triggered_lidars.clear()  # 重置检测触发标志
                self.is_in_detect_range = False  # 重置检测区标志
                self.need_detect_anti_lift = False  # 重置单次检测标志
                self._update_lift_detect_threshold()
                self.logger.info(f"[闭锁记录] 检测到闭锁，记录高度: {self.locked_height:.3f}m, 防吊起阈值更新为: {self.lift_detect_height_threshold:.3f}m")
            
            # 检测开锁信号变化：从True变为False时清空闭锁状态（状态改变）
            if prev_spreader_locked and not self.plc_spreader_locked:
                self.locked_height = 0.0
                self.lift_detect_triggered_lidars.clear()  # 重置检测触发标志
                self.is_in_detect_range = False  # 重置检测区标志
                self.need_detect_anti_lift = False  # 重置单次检测标志
                self._update_lift_detect_threshold()
                self.logger.info(f"[开锁清空] 检测到开锁，清空闭锁状态，防吊起阈值更新为: {self.lift_detect_height_threshold:.3f}m")
            
            # 判断是否在检测区内（阈值 <= 高度 < 5.8）
            prev_is_in_detect_range = self.is_in_detect_range
            self.is_in_detect_range = (self.plc_hoist_height >= self.lift_detect_height_threshold) and \
                                     (self.plc_hoist_height < 5.8)
            
            # 只有“从阈值下方往上”进入检测区，才需要触发一次检测（非debug用于单次检测）
            if (not prev_is_in_detect_range) and self.is_in_detect_range and (prev_hoist_height < self.lift_detect_height_threshold):
                self.need_detect_anti_lift = True
            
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
            # ========== 防吊起检测功能条件判断 ==========
            # 条件：外集卡（OTK） + 闭锁
            is_otk = (self.task_truck_type != "ITK")
            is_locked = self.plc_spreader_locked
            
            # 如果不满足防吊起功能条件（外集卡+闭锁），清空检测触发标志并返回
            if not (is_otk and is_locked):
                self.lift_detect_triggered_lidars.clear()
                return
            
            # ========== 防吊起检测逻辑 ==========
            # 40ft两侧雷达（6号和9号）需要判断高低边
            # 按集卡方向区分"更高的雷达"，其检测区下限在原阈值基础上 +0.2m
            # 集卡方向向右：9号更高；向左：6号更高；无结果/异常：默认向右（9号更高）
            right_higher = (self.truck_direction != "left")
            higher_lidar_id = 9 if right_higher else 6
            effective_threshold = self.lift_detect_height_threshold + (0.2 if id == higher_lidar_id else 0.0)
            
            # 检查是否在有效检测区内（无论什么模式都要检查）
            in_effective_range = (self.plc_hoist_height >= effective_threshold) and (self.plc_hoist_height < 5.8)
            if not in_effective_range:
                return  # 未达到该雷达的有效阈值，不检测
            
            # Debug模式：持续检测
            # 非Debug模式：只检测一次（从检测区外进入检测区内时，所有雷达都要检测一次）
            should_detect = True  # Debug模式默认持续检测
            if not self.debug_mode:
                # 只有在需要单次检测 + 该雷达未触发过 才检测
                should_detect = self.need_detect_anti_lift and (id not in self.lift_detect_triggered_lidars)
            
            if should_detect:
                try:
                    if self.lift_det_queue.qsize() > 2:
                        self.lift_det_queue.get(timeout=0.05)
                    self.lift_det_queue.put((id, points_array, self.plc_hoist_height), timeout=0.05)
                    if not self.debug_mode:
                        self.lift_detect_triggered_lidars.add(id)  # 非Debug模式：标记该雷达已触发检测
                        # 如果所有雷达都已触发检测，清除单次检测标志
                        if len(self.lift_detect_triggered_lidars) >= 2: 
                            self.need_detect_anti_lift = False
                        self.logger.info(f"[防吊起检测] 雷达{id}触发检测，高度: {self.plc_hoist_height:.3f}m，已触发雷达: {self.lift_detect_triggered_lidars}")
                except Empty:
                    pass
                except Full:
                    pass
            
            # camera_id = self.device_data_dict[map_id2key[id]]["camera_id"]
            # region锁钮检测传图 在车道侧视野范围内 / 吊具着箱或者闭锁 
            # if self.plc_spreader_size is None or self.plc_spreader_size == SpreaderSizeEnum.SIZE_20.value:
            #     return
            
            # if (self.plc_trolley_pos < 1.5) and (self.plc_hoist_height < 5.8) and \
            #     (self.plc_spreader_landed or self.plc_spreader_locked):
            #     if self.camlidar_det_queue.qsize() > 2:
            #         self.camlidar_det_queue.get(timeout=0.05)
            #     self.camlidar_det_queue.put((map_id2key[id], camera_id, self.device_data_dict[map_id2key[id]]["img"], 
            #                             self.device_data_dict[map_id2key[id]]["pts"]), timeout=0.05)
            # end region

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
                # int 25/26/27/28 - C14/C15/C16/C17 | int 0=无防砸风险/1=有防砸风险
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
        
        # 3. 检查防吊起检测结果
        try:
            queue_size = self.lift_res_queue.qsize()
            if queue_size > 0:
                # 从队列获取结果: (lidar_id, lifted, pts_roi, lift_height, counts)
                try:
                    result = self.lift_res_queue.get(timeout=0.05)
                    lidar_id, lifted, pts_roi, lift_height, counts = result
                    self.lift_res_dict[lidar_id] = (lifted, pts_roi, lift_height, counts)
                    
                    try:
                        pts_count = pts_roi.shape[0] if pts_roi is not None else 0
                    except Exception as e:
                        pts_count = 0
                    
                    # 打印检测结果（持续打印）
                    print(f"[防吊起检测] 雷达{lidar_id}: lifted={lifted}, height={lift_height:.3f}m, roi_pts={pts_count}")
                except Empty:
                    pass
                except Exception as e:
                    self.logger.error(f"获取防吊起检测结果异常: {traceback.format_exc()}")
                
                # 业务逻辑：根据当前状态判断是否有防吊起风险（
                is_in_detect_range = (self.plc_hoist_height >= self.lift_detect_height_threshold) and \
                                     (self.plc_hoist_height < 5.8)
                
                if is_in_detect_range:
                    # 确定哪个是矮边
                    right_higher = (self.truck_direction != "left")
                    lower_lidar_id = 6 if right_higher else 9  # 矮边雷达ID
                    
                    # 高度分段判断
                    height_above_threshold = self.plc_hoist_height - self.lift_detect_height_threshold
                    if height_above_threshold < 0.2:
                        need_check_both = False
                    else:
                        need_check_both = True
                    
                    # 根据分段判断结果，检查是否有防吊起风险
                    if need_check_both:
                        # 两个雷达都要判断：只要有一个雷达检测到未分离，就认为有防吊起风险
                        if lifted == 0:
                            self.anti_truck_lift_state = 1
                            self.logger.warning(f"[防吊起风险] 雷达{lidar_id}: 在阈值范围内检测到未分离，判定有防吊起风险")
                        else:
                            # 检查所有雷达的结果，只有当所有雷达都检测到分离时，才认为无风险
                            all_lifted = True
                            for lid in [6, 9]:  # 只检查6号和9号
                                if self.lift_res_dict[lid] is not None:
                                    if self.lift_res_dict[lid][0] == 0:  # 有未分离的
                                        all_lifted = False
                                        break
                            
                            if all_lifted:
                                self.anti_truck_lift_state = 0
                                self.logger.info(f"[防吊起风险] 所有雷达均检测到分离，判定无防吊起风险")
                    else:
                        # 只检测矮边：只有矮边雷达检测到未分离才认为有风险
                        if lidar_id == lower_lidar_id:
                            if lifted == 0:
                                self.anti_truck_lift_state = 1
                                self.logger.warning(f"[防吊起风险] 雷达{lidar_id}: 在阈值范围内检测到未分离，判定有防吊起风险")
                            else:
                                # 矮边雷达检测到分离，认为无风险
                                self.anti_truck_lift_state = 0
                else:
                    # 不在检测范围内，持续发送安全
                    self.anti_truck_lift_state = 0
                
                has_update = True
        except Empty:
            pass
        except:
            self.logger.error(traceback.format_exc())
        
        # 检查是否在检测区内（业务逻辑，在timer中统一处理）
        # 如果不在检测区内，发送安全（复位防吊起状态），保证安全
        # 使用PLC回调中已更新的is_in_detect_range标志
        if not self.is_in_detect_range:
            if self.anti_truck_lift_state == 1:
                self.anti_truck_lift_state = 0
                has_update = True
            # 复位检测触发标志
            self.lift_detect_triggered_lidars.clear()
        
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
        
        # 报防吊起的时候，记录未分离的雷达
        if msg.anti_truck_lift == 1:
            unlifted_lidars = []
            for lid in [6, 7, 8, 9]:
                res = self.lift_res_dict.get(lid)
                # 只要有数据并且未分离
                if res is not None and res[0] == 0:
                    unlifted_lidars.append(lid)
            if unlifted_lidars:
                self.logger.warning(f"[集卡防吊起] 未分离雷达: {unlifted_lidars}")
        
        msg.res_key = str(key_id)
        self.side_res_publisher.publish(msg)

    def _build_cntr_lock_result(self, key_id) -> RecognizeResult:
        # 创建图片数据列表，支持多相机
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
            # 如果有图片信息，添加到列表中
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
                    # 注意避免超出索引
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

    cabin_det_worker = SideTruckCabinSmashProcess(input_queue=cabin_det_queue, output_queue=cabin_res_queue,)
    cabin_det_worker.start()

    side_safe_woker = SideSafeProcess(input_queue=camlidar_det_queue, lock_res_queue=lock_res_queue)
    side_safe_woker.start()

    truck_lift_worker = TruckLiftProcess(input_queue=lift_det_queue, lift_res_queue=lift_res_queue)
    truck_lift_worker.start()

    side_40ft_detect_node = SideSafeNode(
        cabin_det_queue=cabin_det_queue, 
        cabin_res_queue=cabin_res_queue, 
        camlidar_det_queue=camlidar_det_queue,
        lock_res_queue=lock_res_queue,
        lift_det_queue=lift_det_queue,
        lift_res_queue=lift_res_queue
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
        # 确保节点销毁时上报异常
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

            if cabin_det_worker.is_alive():
                cabin_det_worker.join()
                cabin_det_worker.kill()
            if side_safe_woker.is_alive():
                side_safe_woker.join()
                side_safe_woker.kill()
            if truck_lift_worker.is_alive():
                truck_lift_worker.join()
                truck_lift_worker.kill()    
                
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e} \n StackTrace: {traceback.format_exc()}")
        
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()    