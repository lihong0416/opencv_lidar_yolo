from collections import deque
from multiprocessing import Queue
from queue import Empty, Full
import time
import traceback
from typing import Any
from loguru._logger import Logger as _Logger

from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
import numpy as np

from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_msgs.msg import PointCloud2
from rtg_common_package.data_objects.enums.rtg_enum import SpreaderSizeEnum
from rtg_algorithm_interfaces.msg import ExecStatusMsg, TruckDetectMsg
from rtg_common_package.lidar_utils import pc2_to_pcd, pc2_to_ndarray

class TruckLiftLidarService:
    def __init__(self, 
                 lift_det_queue: Queue, 
                 lift_res_queue: Queue, 
                 bed_height_det_queue: Queue, 
                 bed_height_res_queue: Queue,
                 config: AlglSideSafetyConfig,
                 logger: _Logger):
        self.config = config
        self.logger = logger

        # 防吊起检测队列
        self.lift_det_queue: Queue = lift_det_queue
        self.lift_res_queue: Queue = lift_res_queue

        # 车板高度检测队列
        self.bed_height_det_queue: Queue = bed_height_det_queue
        self.bed_height_res_queue: Queue = bed_height_res_queue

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
        
        # 当前要检测的雷达ID列表（由node plc回调更新）
        self.detect_lidar_ids: list[int] = []

        self._init_default_res()

    def _init_default_res(self):
        # 集卡防吊起相关状态
        # 箱高与阈值映射：2.6m箱 -> 4.5m, 2.9m箱 -> 4.8m, 空箱 -> 4.5m（默认）
        self.lift_detect_height_threshold: float = 4.5  # 当前防吊起检测高度阈值（米），根据箱高动态计算
        self.device_name_map = {
            6: "device6",
            7: "device7", 
            8: "device8",
            9: "device9"
        }
        self.point_queue_dict = {
            6: deque(maxlen=10),
            7: deque(maxlen=10),
            8: deque(maxlen=10),
            9: deque(maxlen=10),
        }

        self.anti_truck_lift_state: int = 0  # 0: 无防吊起风险 | 1: 有防吊起风险
        self.task_action_type: int = 1  # 动作类型，1=park 2=抓箱 3=放箱

        # ========== 雷达防吊起：预热+两次检测 ==========
        # 雷达检测结果：0=安全，1=有风险
        self.lidar_lift_state: dict[int, int] = {6: 0, 7: 0, 8: 0, 9: 0} 
        # 雷达检测数据 (lifted, pts_roi, lift_height, counts) 
        self.lift_res_dict: dict[int, tuple] = {}
        # 每个雷达的检测次数：0=未检测(预热时为0)，1=已检测1次，2=已检测2次，3=完成
        self.lidar_detect_state: dict = {6: 0, 7: 0, 8: 0, 9: 0}
        # 每个雷达的正式检测结果列表（多帧进行判断高度达标的检测才记录）
        self.lidar_detect_results: dict = {6: [], 7: [], 8: [], 9: []}
        # ========== 防吊起状态机 ==========
        # grab_state: 0=开锁(IDLE), 1=闭锁+着箱(LOCKED_LANDED), 2=闭锁+非着箱(检测状态)
        self.grab_state: int = 0
        # 车板高度检测相关状态（20ft使用雷达7和8）
        self.bed_height_detected: bool = False  # 是否已检测过车板高度（两个雷达都完成）
        # 每个雷达是否已触发检测
        self.bed_height_triggered: dict = {6: False, 7: False,  8: False, 9: False }
        # {lidar_id: height_z}
        self.bed_height_results: dict = { 6: None, 7: None,  8: None, 9: None}
        self.bed_height_diff_threshold: float = 0.15  # 高低差阈值（米），默认0.15m

    def update_plc_data(self, msg: PlcMsg, detect_lidar_ids: list[int]) -> bool:
        """更新PLC数据并执行状态机逻辑，返回是否执行了复位操作"""
        try:  
            # 读取PLC值
            self.plc_hoist_height = msg.hoist_height
            self.plc_hoist_velocity = msg.hoist_velocity 
            self.plc_trolley_pos = msg.trolley_pos
            self.plc_spreader_landed = msg.spreader_landed
            self.plc_spreader_locked = msg.spreader_lock
            self.plc_spreader_unlocked = msg.spreader_unlock

            self.detect_lidar_ids = detect_lidar_ids

            # 是否执行重置操作（从检测状态退出时执行）
            has_reset_state = False

            if msg.spreader_20f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_20.value
            elif msg.spreader_40f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_40.value
            elif msg.spreader_45f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_45.value
            
            # ========== 防吊起状态机前提条件 ==========
            # 外集卡 + 车道侧，不满足直接return
            is_otk = self._is_otk_condition_met()
            is_lane_side = self.plc_trolley_pos < 1.5
            if not (is_otk and is_lane_side):
                # 不满足条件，如果状态不为0则复位
                if self.grab_state != 0:
                    has_reset_state = self._reset_grab_state_to_idle()
                return has_reset_state
            
            # ========== 防吊起状态机逻辑 ==========
            # grab_state: 0=IDLE, 1=闭锁+着箱, 2=检测状态
            old_state = self.grab_state
            
            # 状态2时：收到着箱信号 → 执行完整复位流程
            if self.grab_state == 2 and self.plc_spreader_landed:
                has_reset_state = self._reset_grab_state_to_idle()
            # 开锁 或 退出高度范围 → 回到0
            elif not self.plc_spreader_locked or self.plc_hoist_height >= 5.8:
                self.grab_state = 0
                # 退出时重置车板高度检测状态
                self._reset_bed_height_detect_states()
            # 状态0时：闭锁+着箱 → 切到1
            elif self.grab_state == 0 and self.plc_spreader_locked and self.plc_spreader_landed:
                self._update_lift_detect_threshold()
                self.grab_state = 1
                # 进入状态1时，重置车板高度检测状态（只检测一次）
                self._reset_bed_height_detect_states()
            # 状态1时：闭锁+非着箱 → 切到2
            elif self.grab_state == 1 and self.plc_spreader_locked and not self.plc_spreader_landed:
                self.grab_state = 2
            
            # 状态变化时记录日志
            if old_state != self.grab_state:
                state_names = {0: "IDLE", 1: "闭锁+着箱", 2: "检测"}
                self.logger.info(f"[状态机] {state_names[old_state]} -> {state_names[self.grab_state]}")
                
                # 进入状态2时，初始化雷达检测状态（设为0即可）
                if self.grab_state == 2:
                    self.lidar_detect_state = {6:0, 7: 0, 8: 0, 9: 0}
                    self.lidar_detect_results = {6:[], 7: [], 8: [], 9:[]}
                    self.logger.info(f"[防吊起检测] 进入检测状态，当前高度: {self.plc_hoist_height:.3f}m，阈值: {self.lift_detect_height_threshold:.3f}m")
                
                # 从状态2退出时，重置检测状态
                if old_state == 2:
                    self._reset_lift_detect_states()
                    has_reset_state = True
            
            return has_reset_state
        except Exception as e:
            self.logger.error(traceback.format_exc())
            return False

    def update_truck_detect_data(self, msg: TruckDetectMsg):  
        self.region_has_truck = msg.region_has_truck
        self.truck_direction = msg.truck_direction.result
        self.truck_type = msg.truck_type.result  # 识别到的集卡类型

    def update_exec_status(self, msg: ExecStatusMsg):
        self.task_truck_type = msg.truck_type  # 任务集卡类型
        self.task_action_type = msg.action_type  # 动作类型，1=park 2=抓箱 3=放箱

    def update_lidar_data(self, msg: PointCloud2, id: int):
        try:    
            points_array = pc2_to_ndarray(msg)
            
            self.point_queue_dict[id].append(points_array)
            
            all_points = np.vstack([np.asarray(pcd) for pcd in self.point_queue_dict[id]])

            # ========== 模块前提条件判断 ==========
            if self.plc_spreader_size is None:
                return
            if self.plc_trolley_pos >= 1.5:
                return
            if self.plc_hoist_height >= 5.8:
                return
            
            # ========== 车板高度检测：在 grab_state==1 时检测一次 ==========
            if self.grab_state == 1 and not self.bed_height_detected and id in self.point_queue_dict.keys():
                # 检查该雷达是否已经触发过检测
                if not self.bed_height_triggered[id]:
                    # 检查点云队列是否有足够的帧数（至少5帧，推荐10帧）
                    point_queue_len = len(self.point_queue_dict[id])
                    min_frames_required = 5  # 至少需要5帧点云
                    if point_queue_len < min_frames_required:
                        # 点云帧数不够，等待积累
                        return
                    
                    # 每个雷达只检测一次
                    try:
                        if self.bed_height_det_queue.qsize() > 2:
                            self.bed_height_det_queue.get(timeout=0.05)
                    
                        # 获取矩阵配置和设备名称
                        lift_lidar_config = self.config.LIFT_LIDAR_CONFIG.get(id)
                        if lift_lidar_config is None:
                            self.logger.warning(f"雷达{id} 没有 LIFT_LIDAR_CONFIG 配置")
                        else:
                            matrix_config = lift_lidar_config.EXTRINSIC
                            # 根据雷达ID确定设备名称
                            name =  self.device_name_map[id]
                            device_name = "device_default"
                            ground_name = f"ground_{name}"
                            
                            # 获取RTG编号（从配置中获取，这里需要根据实际情况调整）
                            rtg = getattr(self.config, "RTG_ID", "654")
                            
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
            
            # ========== 雷达防吊起检测：状态0=预热，1/2=正式检测，>=3=完成 ==========
            current_state = self.lidar_detect_state.get(id, 0)
            if current_state >= 4:
                return  # 已完成所有检测
            
            # 高低边判断：集卡向右时8号是高边，向左时7号是高边
            # 使用检测到的高低差阈值，如果没有检测到则使用默认值0.15m
            right_higher = (self.truck_direction != "left")
            higher_lidar_ids = [8, 9] if right_higher else [6, 7]
            height_diff_threshold = self.bed_height_diff_threshold if self.bed_height_detected else 0.15
            effective_threshold = self.lift_detect_height_threshold + (height_diff_threshold if id in higher_lidar_ids else 0.0)
            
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
                    self.logger.info(f"[雷达防吊起] 雷达{id})高度: {self.plc_hoist_height:.3f}m，阈值: {effective_threshold:.3f}m")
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

    def check_bed_height_detect_result(self,):
        try:
            if self.bed_height_res_queue.qsize() == 0:
                return
            
            lidar_id, success, height_z = self.bed_height_res_queue.get_nowait()
            if lidar_id not in self.detect_lidar_ids:
                return
            
            if len(self.detect_lidar_ids) != 2:
                return
            
            if success and height_z is not None:
                self.bed_height_results[lidar_id] = height_z
                self.logger.info(f"[车板高度检测] 雷达{lidar_id} 检测成功: height_z={height_z:.3f}m")
                
                left_lidar_id, right_lidar_id = self.detect_lidar_ids
                # 检查是否两个雷达都检测完成
                if self.bed_height_results[left_lidar_id] is not None and self.bed_height_results[right_lidar_id] is not None:
                    self.bed_height_detected = True
                    # 计算高低差
                    height_left = self.bed_height_results[left_lidar_id]
                    height_right = self.bed_height_results[right_lidar_id]
                    
                    # 根据检测结果判断高低边（z坐标更大的为高边）
                    detected_higher_lidar = right_lidar_id if height_right > height_left else left_lidar_id
                    
                    # 根据集卡方向判断高低边
                    right_higher = (self.truck_direction != "left")
                    direction_higher_lidar = max(self.detect_lidar_ids) if right_higher else min(self.detect_lidar_ids)
                    
                    # 判断检测结果和集卡方向是否一致
                    if detected_higher_lidar == direction_higher_lidar:
                        # 一致，使用检测到的高低差
                        if detected_higher_lidar == right_lidar_id:
                            # 右边雷达是高边，左边雷达是矮边
                            height_diff = abs(height_right - height_left)
                        else:
                            # 左边雷达是高边，右边雷达是矮边
                            height_diff = abs(height_left - height_right)
                        
                        # 更新高低差阈值
                        # wpd add
                        if height_diff < 0.15:
                            self.bed_height_diff_threshold = 0.15
                        else:
                            self.bed_height_diff_threshold = height_diff
                        self.logger.info(f"[车板高度检测] 检测完成: 雷达{left_lidar_id}={height_left:.3f}m, 雷达{right_lidar_id}={height_right:.3f}m, 检测高边=雷达{detected_higher_lidar}, 方向高边=雷达{direction_higher_lidar}, 一致, 高低差={height_diff:.3f}m, 更新阈值={self.bed_height_diff_threshold:.3f}m")
                    else:
                        # 不一致，以集卡方向为主，使用默认值
                        default_threshold = 0.15
                        self.bed_height_diff_threshold = default_threshold
                        self.logger.warning(
                            f"[车板高度检测] 检测结果与集卡方向不一致！"
                            f" 雷达{left_lidar_id}={height_left:.3f}m, 雷达{right_lidar_id}={height_right:.3f}m, "
                            f"检测高边=雷达{detected_higher_lidar}, 方向高边=雷达{direction_higher_lidar}, "
                            f"以集卡方向为主，使用默认阈值={default_threshold:.3f}m"
                        )
                else:
                    self.logger.warning(f"[车板高度检测] 雷达{lidar_id} 检测失败")
        except Empty:
            pass
        except:
            self.logger.error(traceback.format_exc())
    
    def check_lift_detect_result(self,):
        try:
            if self.lift_res_queue.qsize() > 0:
                try:
                    lidar_id, lifted, pts_roi, lift_height, counts = self.lift_res_queue.get(timeout=0.05)
                    self.lift_res_dict[lidar_id] = (lifted, pts_roi, lift_height, counts)
                    
                    try:
                        pts_count = pts_roi.shape[0] if pts_roi is not None else 0
                    except Exception:
                        pts_count = 0
                    
                    # 检测时的高度是否达到阈值（用检测时的高度 lift_height）
                    is_valid_detect = (lift_height >= self.lift_detect_height_threshold) and (lift_height < 5.8)
                    
                    if is_valid_detect:
                        # 高度达标，记录为正式检测结果
                        self.lidar_detect_results[lidar_id].append(lifted)
                        result_count = len(self.lidar_detect_results[lidar_id])
                        self.logger.info(f"[雷达防吊起检测] 雷达{lidar_id} 第{result_count}次正式检测: lifted={lifted}, height={lift_height:.3f}m")
                        
                        # 判断是否两次都未分离
                        results = self.lidar_detect_results[lidar_id]
                        if len(results) >= 2:
                            if all(r == 0 for r in results[-2:]):  # 最近两次都未分离
                                self.lidar_lift_state[lidar_id] = 1
                                self.logger.warning(f"[雷达防吊起风险] 雷达{lidar_id}: 连续2次检测均未分离，确认有防吊起风险")
                            else: 
                                self.lidar_lift_state[lidar_id] = 0
                    else:
                        # 高度未达标，作为预热结果忽略
                        self.logger.info(f"[雷达防吊起检测] 雷达{lidar_id} 预热检测完成（高度: {lift_height:.3f}m < 阈值: {self.lift_detect_height_threshold:.3f}m），结果忽略")
                    
                    print(f"[雷达防吊起检测] 雷达{lidar_id}: lifted={lifted}, height={lift_height:.3f}m, valid={is_valid_detect}, roi_pts={pts_count}")
                except Empty:
                    pass
                except Exception:
                    self.logger.error(f"获取雷达防吊起检测结果异常: {traceback.format_exc()}")
        except Empty:
            pass
        except:
            self.logger.error(traceback.format_exc())

    def _reset_grab_state_to_idle(self) -> bool:
        """复位状态机到IDLE，是否执行复位操作"""
        old_state = self.grab_state
        self.grab_state = 0
        state_names = {0: "IDLE", 1: "闭锁+着箱", 2: "检测"}
        self.logger.info(f"[状态机] {state_names[old_state]} -> IDLE")
        
        # 如果从检测状态退出，执行复位操作
        if old_state == 2:
            self._reset_lift_detect_states()
            return True

        return False
    
    def _reset_bed_height_detect_states(self):
        """复位车板高度检测相关状态"""
        self.bed_height_detected = False
        self.bed_height_triggered = {6: False, 7: False, 8: False, 9: False}
        self.bed_height_results = {6: None, 7: None, 8: None, 9: None}
    
    def _reset_lift_detect_states(self):
        """复位防吊起检测相关状态"""
        # 复位雷达检测状态和结果（设为0即可）
        self.lidar_lift_state = {6: 0, 7: 0, 8: 0, 9: 0}
        self.lift_res_dict: dict[int, tuple] = {}
        self.lidar_detect_state = {6: 0, 7: 0, 8: 0, 9: 0}
        self.lidar_detect_results = {6: [], 7: [], 8: [], 9: []}

    def _is_otk_condition_met(self) -> bool:
        """
        检查防吊起的外集卡条件是否满足
        条件：识别到有集卡 + (识别到的非内集卡 or 任务集卡为非内集卡)
        """
        if not self.region_has_truck:
            return False
        
        # 识别到的是外集卡
        detected_is_otk = self.truck_type == "OTK"
        # 任务集卡为外集卡
        task_is_otk = self.task_truck_type == "OTK"
        
        return detected_is_otk or task_is_otk

    def _update_lift_detect_threshold(self):
        """根据箱高和闭锁高度更新防吊起检测高度阈值"""
        # 如果已闭锁，阈值为闭锁高度+0.3，上限为5.8m
        if self.plc_hoist_height > 0:
            self.lift_detect_height_threshold = min(self.plc_hoist_height + 0.3, 4.8)
        else:
            self.lift_detect_height_threshold = 4.5    
        self.logger.info(f"防吊起检测高度阈值更新为: {self.lift_detect_height_threshold:.3f}m")

    