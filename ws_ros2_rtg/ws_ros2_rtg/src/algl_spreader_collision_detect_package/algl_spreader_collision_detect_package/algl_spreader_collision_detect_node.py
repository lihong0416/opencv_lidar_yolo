from multiprocessing import Queue
from queue import Empty, Full
import traceback
from typing import Optional
import time

from narwhals import col
import numpy as np
from rtg_common_package import plc_utils
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
from algl_spreader_collision_detect_package.data_base import SpreaderCollisionInputData, SpreaderCollisionOutputData, SpreaderCollisionWorkerContext
from torch import stack
import ufoLib2
from rtg_common_package.lidar_utils import pc2_to_ndarray
from algl_spreader_collision_detect_package.data_base import SpreaderCollisionDetectResult
from algl_spreader_collision_detect_package.utils.container_detector import ContainerDetector
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from sensor_msgs.msg import PointCloud2, PointCloud
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from rtg_common_package.base.camera_base import FrameStruct
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from algorithms_package.configs.algl_config_base import AlglSpreaderCollisionDetectConfig
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import qos_profile_sensor_data
from rtg_algorithm_interfaces.msg import ExecStatusMsg, SpreaderCollisionMsg
from rclpy.publisher import Publisher
from std_msgs.msg import Header
from algl_spreader_collision_detect_package.utils.laser_save_service import LaserSaveService

class SpreaderCollisionDetectNode(AlgorithmServiceNodeWithExceptionReporter[AlglSpreaderCollisionDetectConfig]):
    def __init__(self, worker_contexts: list[SpreaderCollisionWorkerContext]):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(23))

        self.plc_info: PlcRtgStatus | None= None

        self.worker_contexts = worker_contexts

        self.spreader_collision_detect_dict: dict[int, SpreaderCollisionOutputData] = {}
        self.spreader_collision_detect_res:SpreaderCollisionDetectResult = SpreaderCollisionDetectResult()

        qos_profile_sensor_data.depth=1
        self.spreader_collision_publisher: Publisher = self.create_publisher(
            msg_type=SpreaderCollisionMsg,
            topic="/algl/SpreaderCollisionMsg",
            qos_profile=qos_profile_sensor_data,
        )

        self.timer = self.create_timer(
            timer_period_sec=0.04,
            callback=self._timer_callback
        )

        self.task_object_height = 0.0 # 箱高度，单位米（自动作业）
        self.is_calc_container_height = True  # 是否计算集装箱高度
        self.container_height = 0.0  # 集装箱高度，单位米（雷达检测）
        self.container_height_dict: dict[int, float] = {} # 记录每个激光对应的集装箱高度
        self.container_detector: ContainerDetector = ContainerDetector(
            min_x_span=self.ALGL_CONFIG.MIN_X_SPAN,
            container_height_roi_x=self.ALGL_CONFIG.CONTAINER_HEIGHT_ROI_X,
            container_height_roi_y=self.ALGL_CONFIG.CONTAINER_HEIGHT_ROI_Y,
            container_height_threshold=self.ALGL_CONFIG.CONTAINER_HEIGHT_THRESHOLD
        )
        
        self._init_exec_status_subscriber()

        self.debug_save_root_height = "./debug_img_save/spreader_collision/laser_hight_count"
        self.hight_count_save_service = LaserSaveService(self.debug_save_root_height)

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
        try: 
            self.task_object_height = msg.object_height
        except Exception as e:
            self.logger.error(f"Failed to process exec status message: {traceback.format_exc()}")

    def _get_worker_context(self, device_id) -> Optional[SpreaderCollisionWorkerContext]:
        """根据相机ID获取对应的Worker上下文"""
        if self.worker_contexts is not None:
            return next(
                (
                    context
                    for context in self.worker_contexts
                    if context.device_id == device_id
                ),
                None,
            )
        return None
    
    def _is_spreader_collision_detect(self) -> bool:
        """判断是否进行吊具碰撞检测（基于大小车和起升方向检测的大前提条件）"""
        # TODO 条件待完善
        if self.plc_info is None:
            return False
        
        if self.plc_info.trolley_pos < 3:
            return False
        
        # 起升高度大于20米时，不进行碰撞检测
        if self.plc_info.hoist_height > 20:
            return False
        
        return True
    
    def _is_hoist_collision_detect(self) -> bool:
        """判断是否进行起升碰撞检测"""
        if self.plc_info is None:
            return False
        
        # 起升高度小于3.5米时，不进行起升方向碰撞检测
        if self.plc_info.hoist_height < 3.5:
            return False
        
        return True

    def _get_row_collision_result(self):
        """吊具方向碰撞检测汇总"""
        # 吊具与箱区内相邻排集装箱距离过近,需要限速0=无,1=往前限速,2=往后限速,3=两侧限速
        stack_container_collision_row_limit = 0
        # 吊具与箱区内相邻排集装箱距离过近,需要停止移动0=无,1=前停止,2=后停止,3=两侧停止
        stack_container_collision_row_stop = 0

        row_front_res_list = [item for item in self.spreader_collision_detect_dict.values() if item.device_id in [44, 45]]
        row_front_limt_res_list = [item for item in row_front_res_list if item.side_limit_signal == 1]
        row_front_stop_res_list = [item for item in row_front_res_list if item.side_stop_signal == 1]

        row_back_res_list = [item for item in self.spreader_collision_detect_dict.values() if item.device_id in [41, 42]]
        row_back_limt_res_list = [item for item in row_back_res_list if item.side_limit_signal == 1]
        row_back_stop_res_list = [item for item in row_back_res_list if item.side_stop_signal == 1]

        # 限速综合判断
        if len(row_front_limt_res_list) > 0 and len(row_back_limt_res_list) > 0:
            stack_container_collision_row_limit = 3 # 两侧限速
        elif len(row_front_limt_res_list) > 0:
            stack_container_collision_row_limit = 1 # 前侧限速
        elif len(row_back_limt_res_list) > 0:
            stack_container_collision_row_limit = 2 # 后退侧限速
        else:
            stack_container_collision_row_limit = 0

        # 停止综合判断
        if len(row_front_stop_res_list) > 0 and len(row_back_stop_res_list) > 0:
            stack_container_collision_row_stop = 3 # 两侧停止
        elif len(row_front_stop_res_list) > 0:
            stack_container_collision_row_stop = 1 # 前进停止
        elif len(row_back_stop_res_list) > 0:
            stack_container_collision_row_stop = 2 # 后退侧停止
        else:
            stack_container_collision_row_stop = 0

        return stack_container_collision_row_limit, stack_container_collision_row_stop
    
    def _get_bay_collision_result(self):
        """大车方向碰撞检测汇总"""
        # 吊具与箱区内相邻贝集装箱距离过近,需要限速0=无,1=往前限速,2=往后限速,3=两侧限速
        stack_container_collision_bay_limit = 0
        # 吊具与箱区内相邻贝集装箱距离过近,需要停止移动0=无,1=前停止,2=后停止,3=两侧停止
        stack_container_collision_bay_stop = 0

        bay_left_res = self.spreader_collision_detect_dict.get(40, None)
        bay_left_limt_res = bay_left_res.side_limit_signal if bay_left_res is not None and bay_left_res.side_limit_signal == 1 else 0
        bay_left_stop_res = bay_left_res.side_stop_signal if bay_left_res is not None and bay_left_res.side_stop_signal == 1 else 0

        bay_right_res = self.spreader_collision_detect_dict.get(43, None)
        bay_right_limt_res = bay_right_res.side_limit_signal if bay_right_res is not None and bay_right_res.side_limit_signal == 1 else 0
        bay_right_stop_res = bay_right_res.side_stop_signal if bay_right_res is not None and bay_right_res.side_stop_signal == 1 else 0

        # 限速综合判断
        if bay_left_limt_res > 0 and bay_right_limt_res> 0:
            stack_container_collision_bay_limit = 3 # 两侧限速
        elif bay_left_limt_res > 0:
            stack_container_collision_bay_limit = 1 # 左侧限速
        elif bay_right_limt_res > 0:
            stack_container_collision_bay_limit = 2 # 右侧限速
        else:
            stack_container_collision_bay_limit = 0

        # 停止综合判断
        if bay_left_stop_res > 0 and bay_right_stop_res > 0:
            stack_container_collision_bay_stop = 3 # 两侧停止
        elif bay_left_stop_res > 0:
            stack_container_collision_bay_stop = 1 # 左侧停止
        elif bay_right_stop_res > 0:
            stack_container_collision_bay_stop = 2 # 右侧停止
        else:
            stack_container_collision_bay_stop = 0

        return stack_container_collision_bay_limit, stack_container_collision_bay_stop

    def _get_hoist_collision_result(self):
        """起升方向碰撞检测汇总"""
        # 吊具下放有碰撞风险，需要停止下放0=无，1=减速，2=停止，3=轻微减速
        stack_container_collision_hoist_stop = 0
        if  any(item.lower_stop_signal ==1 for item in self.spreader_collision_detect_dict.values()):
            stack_container_collision_hoist_stop = 2  # 停止
        elif any(item.lower_limit_signal ==1 for item in self.spreader_collision_detect_dict.values()):
            stack_container_collision_hoist_stop = 1  # 减速
        elif any(item.lower_limit_signal ==2 for item in self.spreader_collision_detect_dict.values()):
            stack_container_collision_hoist_stop = 3  # 轻微减速
        else:
            stack_container_collision_hoist_stop = 0  # 正常

        return stack_container_collision_hoist_stop
    
    def _is_mode_manual(self):
        """判断是否是手动模式"""
        if self.plc_info is None:
            return False
        
        if self.plc_info.ctrl_mode_manual and self.plc_info.ctrl_mode_remote:
            return True
        
        return False
    
    def _set_container_height(self, device_id: int, msg: PointCloud2):
        """
        获取集装箱高度，仅在吊具闭锁且吊具高度大于20米时触发
        通过多个激光雷达检测集装箱高度，取一致的高度值
        """
        if self.plc_info is None:
            return

        if self.plc_info.spreader_unlock or self.plc_info.hoist_height < 20:
            return
        
        # 已检测到集装箱高度不再计算，即触发计算后只计算一次
        if self.is_calc_container_height is False:
            return
        
        # FIXME L11（45）有误差，暂不使用
        map_device = [41, 42, 44, 45]  # 对应小车方向激光
        if device_id not in map_device:
            return
        
        if len(self.container_height_dict) == len(map_device):
            return

        if device_id not in self.container_height_dict:
            points = pc2_to_ndarray(msg)
            height = self.container_detector.get_container_height(points)
            # 保存计算箱高的点云数据，便于后续分析优化算法
            current_time = time.localtime()
            hoist_height = self.plc_info.hoist_height if self.plc_info is not None else 0.0
            if self.hight_count_save_service is not None:
                self.hight_count_save_service._debug_save_npy(device_id, points, current_time)
                self.logger.info(f"({device_id}) 计算箱高，已保存点云数据，吊具高度: {hoist_height}m")
            self.container_height_dict[device_id] = height

        if len(self.container_height_dict) == len(map_device):
            if len(set(self.container_height_dict.values())) == 1:
                self.container_height = list(self.container_height_dict.values())[0]
                self.logger.info(f"检测到集装箱高度: {self.container_height}m")
            else:
                self.container_height = 2.9  # 雷达检测值有误差时，默认2.9米
                # log_txt = ""
                # for k, v in self.container_height_dict.items():
                #     log_txt += f"[Laser {k}: height={v}] "
                    
                self.logger.info(f"雷达检测集装箱高度不一致, 默认2.9m处理")

            self.is_calc_container_height = False
    
    def _publish_collision_result(self):
        """发布碰撞检测结果"""
        msg = SpreaderCollisionMsg()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()

        msg.stack_container_collision_row_limit = self.spreader_collision_detect_res.stack_container_collision_row_limit
        msg.stack_container_collision_row_stop = self.spreader_collision_detect_res.stack_container_collision_row_stop
        msg.stack_container_collision_bay_limit = self.spreader_collision_detect_res.stack_container_collision_bay_limit
        msg.stack_container_collision_bay_stop = self.spreader_collision_detect_res.stack_container_collision_bay_stop
        msg.stack_container_collision_hoist_stop = self.spreader_collision_detect_res.stack_container_collision_hoist_stop
        msg.spreader_front_collision_distance = self.spreader_collision_detect_res.spreader_front_collision_distance
        msg.spreader_back_collision_distance = self.spreader_collision_detect_res.spreader_back_collision_distance
        msg.spreader_right_collision_distance = self.spreader_collision_detect_res.spreader_right_collision_distance
        msg.spreader_left_collision_distance = self.spreader_collision_detect_res.spreader_left_collision_distance
        msg.hoist_collision_distance = self.spreader_collision_detect_res.hoist_collision_distance

        self.spreader_collision_publisher.publish(msg)

    def _timer_callback(self):
        try:
            # 从各个Worker上下文收集检测结果
            detect_data_list: list[SpreaderCollisionOutputData] = []
            for worker_context in self.worker_contexts:
                try:
                    detect_data: SpreaderCollisionOutputData = worker_context.output_queue.get_nowait()
                    detect_data_list.append(detect_data)
                except:
                    continue
            
            if self._is_spreader_collision_detect():
                if len(detect_data_list) > 0:
                    for detect_data in detect_data_list:
                        self.spreader_collision_detect_dict[detect_data.device_id] = detect_data
                        
                        # 仅在有“停止”类信号时打印日志，避免单纯限速时日志过于频繁
                        if detect_data.side_stop_signal > 0 or detect_data.lower_stop_signal > 0:
                            hoist_height = self.plc_info.hoist_height if self.plc_info is not None else 0
                            self.logger.warning(
                                f"碰撞检测（停止），设备：{detect_data.device_name}({detect_data.device_id})，吊具高度：{hoist_height}，箱类型：{detect_data.height_type}，"
                                f"侧面限速信号：{detect_data.side_limit_signal}，侧面停止信号：{detect_data.side_stop_signal}，"
                                f"起升限速信号：{detect_data.lower_limit_signal}，起升停止信号：{detect_data.lower_stop_signal}"
                            )

                # 汇总碰撞检测结果
                collision_row_limit, collision_row_stop = self._get_row_collision_result()
                collision_bay_limit, collision_bay_stop = self._get_bay_collision_result()

                collision_hoist_stop = 0
                if self._is_hoist_collision_detect():
                    collision_hoist_stop = self._get_hoist_collision_result()

                self.spreader_collision_detect_res = SpreaderCollisionDetectResult(
                    stack_container_collision_row_limit=collision_row_limit,
                    stack_container_collision_row_stop=collision_row_stop,
                    stack_container_collision_bay_limit=collision_bay_limit,
                    stack_container_collision_bay_stop=collision_bay_stop,
                    stack_container_collision_hoist_stop=collision_hoist_stop,
                    spreader_front_collision_distance=0.0,
                    spreader_back_collision_distance=0.0,
                    spreader_right_collision_distance=0.0,
                    spreader_left_collision_distance=0.0,
                    hoist_collision_distance=0.0
                )

                # 综合日志同样仅在存在“停止”类动作（包括起升停止>1）时打印
                if collision_row_stop > 0 or collision_bay_stop > 0 or collision_hoist_stop > 1:
                    self.logger.info(
                        f"碰撞综合检测结果（停止）：小车方向限速:{collision_row_limit}，小车方向停止:{collision_row_stop}，"
                        f"大车方向限速:{collision_bay_limit}，大车方向停止:{collision_bay_stop}，起升停止:{collision_hoist_stop}"
                    )
            else:
                # 重置检测结果
                self.spreader_collision_detect_dict.clear()
                self.spreader_collision_detect_res = SpreaderCollisionDetectResult(
                    stack_container_collision_row_limit=0,
                    stack_container_collision_row_stop=0,
                    stack_container_collision_bay_limit=0,
                    stack_container_collision_bay_stop=0,
                    stack_container_collision_hoist_stop=0,
                    spreader_front_collision_distance=0.0,
                    spreader_back_collision_distance=0.0,
                    spreader_right_collision_distance=0.0,
                    spreader_left_collision_distance=0.0,
                    hoist_collision_distance=0.0
                )

            self._publish_collision_result()
            
        except Exception as e:
            self.logger.error(f"_timer_callback except: {e}")

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        pass

    def _lidar_callback(self, msg: PointCloud2, lidar_id: int):
        try:
            # 手动模式下，计算集装箱高度（仅在集装箱高度未设置时进行检测）
            # if self._is_mode_manual():
            #     self._set_container_height(lidar_id, msg)

            # 自动、手动模式下，吊具闭锁且起升高度大于20米时，计算集装箱高度
            self._set_container_height(lidar_id, msg)

            if self._is_spreader_collision_detect() is False:
                return
            

            # 根据作业模式选择集装箱高度
            object_height = 0
            if self._is_mode_manual():
                object_height = self.container_height
                # 如果自动作业模式下突然切手动，且没有检测到集装箱高度，则使用任务给的箱高
                if self.task_object_height is not None and self.task_object_height > 0:
                    object_height = round(self.task_object_height,1)
            else:
                object_height = round(self.task_object_height,1)

            # 校验任务箱高和雷达检测箱高是否一致
            if not self._is_mode_manual() and self.container_height != self.task_object_height:
                self.logger.info(f"当前吊具高度 {self.plc_info.hoist_height if self.plc_info is not None else 0.0}m, 集装箱高度 {self.container_height}m, 任务箱高 {self.task_object_height}m, 计算箱高和任务箱高不一致")

            # 空吊具高度置0
            if self.plc_info is None or self.plc_info.spreader_unlock:
                object_height = 0
                
            #吊具闭锁且箱高为0，强制设置成2.9m
            if  object_height == 0.0 and self.plc_info is not None and not self.plc_info.spreader_unlock:
                object_height = 2.9

            np_points = pc2_to_ndarray(msg)
            input_data = SpreaderCollisionInputData(
                device_id=lidar_id,
                task_object_height = object_height,
                hoist_height = self.plc_info.hoist_height if self.plc_info is not None else 0.0,
                trolley_pos = self.plc_info.trolley_pos if self.plc_info is not None else 0.0,
                points=np_points
            )
        
            worker_context = self._get_worker_context(lidar_id)

            if worker_context is None:
                self.logger.debug(f"未找到雷达{lidar_id}对应的Worker上下文,跳过处理")
                return
            
            if worker_context.input_queue.qsize() > 0:
                try:
                    worker_context.input_queue.get_nowait()
                except Exception as e:
                    pass
            worker_context.input_queue.put(input_data, timeout=0.002)
        except Full as e:
            pass
        except Empty as e:
            pass
        except Exception as e:
            self.logger.error(f"_laser_callback except: {e}")

    def _laser_callback(self, msg: PointCloud, id: int):
        pass

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        pass

    def _rtk_callback(self, msg: RtkMsg):
        pass

    def _plc_callback(self, msg: PlcMsg):
        try:
            # 处理PLC数据
            self.plc_info = plc_utils.ros_to_zmq(msg)

            # 非手动模式下,吊具开锁时,清除残留任务箱高,避免对后续作业造成干
            if not self._is_mode_manual() and self.plc_info.spreader_unlock:
                self.container_height = 0.0
                self.container_height_dict = {}
                self.is_calc_container_height = True

            # 手动模式下，吊具开锁时，重置集装箱高度计算状态
            if self._is_mode_manual() and self.plc_info.spreader_unlock:
                self.is_calc_container_height = True
                self.container_height_dict = {}
        except Exception as e:
            self.logger.error(f"_plc_callback except: {e}")