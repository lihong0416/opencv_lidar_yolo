from multiprocessing import Queue
import os
import threading
from typing import Optional
from algorithms_package.configs.algl_config_base import AlglStackLandDetectConfig
import numpy as np
from rtg_common_package import plc_utils
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from algl_stack_land_detect_package.workers.laser_detect_worker import LaserDetectWorker
from algl_stack_land_detect_package.data_base import ContrainerStackDetectResult
from rtg_common_package.lidar_utils import pc2_to_ndarray
from algl_stack_land_detect_package.data_base import LaserDetectInputData
from algl_stack_land_detect_package.utils.container_detector import ContainerDetector
from algl_stack_land_detect_package.utils.laser_save_service import LaserSaveService
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
import rclpy
from sensor_msgs.msg import PointCloud2, PointCloud
from rtg_algorithm_interfaces.msg import ExecStatusMsg, StackLandLaserDetMsg, StackLandLaserDetObj, SpreaderCntrHeight
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from std_msgs.msg import Header
from queue import Empty, Full
import time
from rtg_common_package.base.camera_base import FrameStruct
from rclpy.qos import qos_profile_sensor_data
import traceback
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum


class StackLandLaserDetectNode(AlgorithmServiceNodeWithExceptionReporter[AlglStackLandDetectConfig]):
    def __init__(self, laser_input_queue, laser_output_queue):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(24))

        qos_profile_sensor_data.depth = 1
        self.stack_land_laser_detect_publisher: Publisher = self.create_publisher(
            msg_type=StackLandLaserDetMsg,
            topic="/algl/StackLandLaserDetMsg",
            qos_profile=qos_profile_sensor_data
        )

        self.spreader_container_height_publisher: Publisher = self.create_publisher(
            msg_type=SpreaderCntrHeight,
            topic="/algl/SpreaderCntrHeight",
            qos_profile=qos_profile_sensor_data
        )

        self.timer = self.create_timer(
            timer_period_sec=0.04,
            callback=self._timer_callback
        )

        self.laser_device_map ={
            40: "L6",
            41: "L7",
            42: "L8",
            43: "L9",
            44: "L10",
            45: "L11",
        }

        self.latest_laser_msg_dict = {}
        # 激光设备遮挡字典，{key=device_name, value=is_occluded}
        # self.laser_occlusion_dict = {}
        # 用于记录每个设备连续遮挡的帧数
        self.occlusion_frame_counter: dict[int, int] = {}
        # 用于记录每个设备是否已经处于“遮挡激活”状态（防止重复上报）
        self.is_occlusion_active: dict[int, bool] = {} 
        # 配置连续遮挡多少帧才触发报警/保存
        self.occlusion_trigger_threshold = 10
        cb_group = MutuallyExclusiveCallbackGroup()
        self.exception_report_timer = self.create_timer(
            timer_period_sec=1,
            callback=self._report_exception_callback,
            callback_group=cb_group
        )

        # 初始化数据保存服务（用于遮挡时保存数据）
        self.debug_save_root = "./debug_img_save/stack_land/laser_occlusion"
        self.debug_save_root_height = "./debug_img_save/stack_land/laser_hight_count"
        self.laser_save_service = None
        self.hight_count_save_service = LaserSaveService(self.debug_save_root_height)
        self.laser_save_service = LaserSaveService(self.debug_save_root)
        
        # 记录每个设备上次保存遮挡数据的时间，用于避免频繁保存
        self.last_occlusion_save_time: dict[int, float] = {}
        self.occlusion_save_interval = 5.0  # 同一设备遮挡数据保存间隔（秒）

        self.laser_input_queue = laser_input_queue
        self.laser_output_queue = laser_output_queue

        self.plc_info = None
        
        self.laser_result: Optional[ContrainerStackDetectResult] = None

        self.laser_detect_status = 0 # 0 -- 未检测；1 -- 检测完成
        self.is_first_frame = True
        self.spreader_landed_time = None # 记录着箱时间点
        self.got_res = False

        self.task_object_height = 0.0  # 箱高度，单位米（自动作业）
        self.is_calc_container_height = False  # 是否计算集装箱高度
        self.container_height = 0.0  # 集装箱高度，单位米（雷达检测）
        self.container_height_dict: dict[int, float] = {} # 记录每个激光对应的集装箱高度
        self.trolly_container_detector: ContainerDetector = ContainerDetector(
            min_x_span=self.ALGL_CONFIG.LASER_TROLLEY_CONFIG.MIN_X_SPAN,
            container_height_roi_x=self.ALGL_CONFIG.LASER_TROLLEY_CONFIG.CONTAINER_HEIGHT_ROI_X,
            container_height_roi_y=self.ALGL_CONFIG.LASER_TROLLEY_CONFIG.CONTAINER_HEIGHT_ROI_Y,
            container_height_threshold=self.ALGL_CONFIG.LASER_TROLLEY_CONFIG.CONTAINER_HEIGHT_THRESHOLD,
            occlusion_radius = self.ALGL_CONFIG.LASER_TROLLEY_CONFIG.OCCLUSION_RADIUS,
            occlusion_angle_sectors = self.ALGL_CONFIG.LASER_TROLLEY_CONFIG.OCCLUSION_ANGLE_SECTORS,
            occlusion_threshold = self.ALGL_CONFIG.LASER_TROLLEY_CONFIG.OCCLUSION_THRESHOLD
        )

        self.gantry_container_detector: ContainerDetector = ContainerDetector(
            min_x_span=self.ALGL_CONFIG.LASER_GANTRY_CONFIG.MIN_X_SPAN,
            container_height_roi_x=self.ALGL_CONFIG.LASER_GANTRY_CONFIG.CONTAINER_HEIGHT_ROI_X,
            container_height_roi_y=self.ALGL_CONFIG.LASER_GANTRY_CONFIG.CONTAINER_HEIGHT_ROI_Y,
            container_height_threshold=self.ALGL_CONFIG.LASER_GANTRY_CONFIG.CONTAINER_HEIGHT_THRESHOLD,
            occlusion_radius = self.ALGL_CONFIG.LASER_GANTRY_CONFIG.OCCLUSION_RADIUS,
            occlusion_angle_sectors = self.ALGL_CONFIG.LASER_GANTRY_CONFIG.OCCLUSION_ANGLE_SECTORS,
            occlusion_threshold = self.ALGL_CONFIG.LASER_GANTRY_CONFIG.OCCLUSION_THRESHOLD
        )

        self._init_exec_status_subscriber()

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

    def _is_land_laser_detect(self):
        # 没有plc信息或未着箱时不处理2d激光点云
        if self.plc_info is None:
            return False
        
        # 已检测过就不再处理激光点云，plc回调中非着箱时会更新laser_detect_status=0
        if self.laser_detect_status != 0:
            return False

        # 为了防止spreader_landed抖动，延时1秒钟后才认为是着箱状态，才开始处理激光点云
        if self.spreader_landed_time is None or (time.time() - self.spreader_landed_time) < 1:
            return False

        # FIXME 激光点云处理条件：
        # 1. 堆场侧：小车位置>3m（第一栋中心，小车位置3.45m）
        # 2. 非首层箱：吊具高度>3m（20尺2.6m，40尺2.9m）
        # 3. 吊具带箱：吊具闭锁状态
        # 4. 吊具处于着箱状态
        if self.plc_info.trolley_pos < 3 or self.plc_info.hoist_height < 3:
            return False
        
        if self.plc_info.spreader_lock and self.plc_info.spreader_landed:
            return True
        else:
            return False

    def _is_mode_manual(self):
        """判断是否是手动模式"""
        if self.plc_info is None:
            return False
        
        if self.plc_info.ctrl_mode_manual and self.plc_info.ctrl_mode_remote:
            return True
        
        return False
    
    def _set_container_height(self, device_id: int, msg: PointCloud2):
        """
        获取集装箱高度，仅在集装箱高度未设置时进行检测
        """
        if self.plc_info is None:
            return

        if self.plc_info.spreader_unlock or self.plc_info.hoist_height < 20:
            return
        
        # 已检测到集装箱高度不再计算，即触发计算后只计算一次
        if self.is_calc_container_height is False:
            return
        
        # FIXME L11（45）有误差，暂不使用
        map_device = [41, 42, 44]  # 对应小车方向激光
        if device_id not in map_device:
            return

        if len(self.container_height_dict) == len(map_device):
            return
        
        if device_id not in self.container_height_dict:
            points = pc2_to_ndarray(msg)

            if device_id in [40, 43]:
                height = self.gantry_container_detector.get_container_height(points)
            else:
                height = self.trolly_container_detector.get_container_height(points)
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
                self.got_res = True
                self.logger.info(f"检测到集装箱高度: {self.container_height}m")
            else:
                self.container_height = 2.9  # 雷达检测值有误差时，默认2.9米
                self.got_res = False
                # log_txt = ""
                # for k, v in self.container_height_dict.items():
                #     log_txt += f"[Laser {k}: height={v}] "
                    
                self.logger.info(f"雷达检测集装箱高度不一致, 默认2.9m处理")
    
    # 吊具带箱时，箱高上报
    def _publish_laser_container_height_res(self):
        msg = SpreaderCntrHeight()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        if self.got_res is True and type(self.container_height) is float:
            msg.container_height = self.container_height
            msg.state = 1
        else:
            msg.container_height = 0.0
            msg.state = 0
        self.spreader_container_height_publisher.publish(msg)
    
    
    def _publish_laser_detect_result(self):
        """发布雷达检测结果"""
        msg = StackLandLaserDetMsg()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()

        if self.laser_result is not None:
            msg.land_state = 1 if self.laser_result.is_valid else 0
            msg.laser_list = []
            for device_id, det_result in self.laser_result.detect_results.items():
                det_obj = StackLandLaserDetObj()
                det_obj.device_id = device_id
                det_obj.state = det_result.state
                det_obj.distance = float(det_result.distance) if det_result.distance is not None else -1.0
                det_obj.type = det_result.type
                msg.laser_list.append(det_obj)
        else:
            msg.land_state = -1  # 未检测
            msg.laser_list = []

        self.stack_land_laser_detect_publisher.publish(msg)

    def _timer_callback(self):
        try:
            try:
                if self._is_land_laser_detect():
                    if self.laser_output_queue.qsize() > 0:
                        self.laser_result: Optional[ContrainerStackDetectResult] = self.laser_output_queue.get_nowait()

                        is_valid = self.laser_result.is_valid if self.laser_result is not None else False
                        self.laser_detect_status = 1 # 检测完成
                        self.logger.info(f"2D激光检测结果, land state: {is_valid}")
                else:
                    self.laser_output_queue.get_nowait()  # 清空队列，防止有旧数据残留
            except:
                pass

            # 发布消息
            self._publish_laser_detect_result()
            self._publish_laser_container_height_res()
        except Exception as e:
            self.logger.error(f"Failed in laser detect timer callback: {traceback.format_exc()}")

    def _report_exception_callback(self):
        for device_id, msg in self.latest_laser_msg_dict.items():
            if msg is None:
                continue
            
            np_points = pc2_to_ndarray(msg)
            
            # --- 初始化 ---
            # 初始化计数器
            if device_id not in self.occlusion_frame_counter:
                self.occlusion_frame_counter[device_id] = 0
            # 初始化激活状态
            if device_id not in self.is_occlusion_active:
                self.is_occlusion_active[device_id] = False

            # --- 遮挡检测 ---
            if device_id in [40, 43]:
                is_occlusion, detail = self.gantry_container_detector._check_occlusion(np_points)
            else:
                is_occlusion, detail = self.trolly_container_detector._check_occlusion(np_points)

            occlusion_device = self.laser_device_map.get(device_id)
            if occlusion_device is None:
                continue

            # --- 核心逻辑：帧计数与状态机 ---
            
            # 1. 如果检测到遮挡，计数器累加
            if is_occlusion:
                self.occlusion_frame_counter[device_id] += 1
            else:
                # 如果未检测到遮挡，计数器重置
                self.occlusion_frame_counter[device_id] = 0

            # 2. 获取当前的计数状态
            current_count = self.occlusion_frame_counter[device_id]
            # 标记是否满足触发条件 (计数 >= 10)
            should_trigger = (current_count >= self.occlusion_trigger_threshold)

            # --- 状态转移逻辑 (关键) ---

            # 应该触发遮挡 (从正常 -> 遮挡) ---
            # 条件：需要触发 且 还未处于激活状态
            if should_trigger and (not self.is_occlusion_active[device_id]):
                # 1. 标记为激活状态
                self.is_occlusion_active[device_id] = True
                
                # 2. 保存点云 (只保存一次)
                if self.laser_save_service is not None:
                    try:
                        current_time = time.localtime()
                        hoist_height = self.plc_info.hoist_height if self.plc_info is not None else 0.0
                        self.laser_save_service._debug_save_npy(device_id, np_points, current_time)
                        self.logger.info(f"【触发】设备 {occlusion_device}({device_id}) 连续遮挡 {current_count} 帧，已保存点云。吊具高度: {hoist_height}m")
                    except Exception as e:
                        self.logger.error(f"保存遮挡点云数据失败: {traceback.format_exc()}")
                
                # 3. 上报异常
                self.exception_reporter.report_exception(ExceptionCodeEnum.E210, f"Device {occlusion_device} line of sight is obstructed")

            # 遮挡恢复 (从遮挡 -> 正常) ---
            # 条件：计数器为0 (代表当前帧无遮挡) 且 之前处于激活状态
            elif (current_count == 0) and self.is_occlusion_active[device_id]:
                # 1. 标记为非激活状态
                self.is_occlusion_active[device_id] = False
                
                # 2. 上报恢复
                self.exception_reporter.report_exception_solved(ExceptionCodeEnum.E210, f"Device {occlusion_device} vision returns to normal")

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        pass

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        raise NotImplementedError

    def _lidar_callback(self, msg: PointCloud2, id: int):
        try:
            # 缓存最后一帧的雷达消息
            self.latest_laser_msg_dict[id] = msg

            # 手动模式下，计算集装箱高度（仅在集装箱高度未设置时进行检测）
            # if self._is_mode_manual():
            #     self._set_container_height(id, msg)
            self._set_container_height(id, msg)

            if self._is_land_laser_detect() is False:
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

            np_points = pc2_to_ndarray(msg)
            det_data = LaserDetectInputData(
                device_id=id,
                is_first_frame=self.is_first_frame,
                object_height= object_height,
                points=np_points
            )

            if self.laser_input_queue.full():
                self.laser_input_queue.get_nowait()
            self.laser_input_queue.put(det_data, timeout=0.002)

            self.is_first_frame = False
        except Empty:
            pass
        except Full:
            pass
        except Exception as e:
            self.logger.error(f"Failed to process laser{id} message: {traceback.format_exc()}")

    def _plc_callback(self, msg: PlcMsg):
        '''
            img_gantry_deviation/gantry_angle
        '''
        try:
            self.plc_info = plc_utils.ros_to_zmq(msg)

            """重置检测状态"""
            if not self.plc_info.spreader_landed:
                # 为了防止spreader_landed抖动，延时2秒钟后才重置检测状态
                if (time.time() - (self.spreader_landed_time or 0)) > 2:
                    self.spreader_landed_time = None
                    self.laser_detect_status = 0
                    self.is_first_frame = True
                    self.laser_result = None
            else:
                 if self.spreader_landed_time is None:
                    self.spreader_landed_time = time.time()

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
            # self.logger.error(f"Failed to process plc message: {traceback.format_exc()}")
            pass

    def _sync_callback(self, *msgs):
        pass

    def _rtk_callback(self, msg: RtkMsg):
        raise NotImplementedError

    def _laser_callback(self, msg: PointCloud, id: int):
        pass


def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("algl_stack_land_laser_detect_node")

    laser_input_queue: Queue = Queue(maxsize=6)
    laser_output_queue: Queue = Queue(maxsize=1)

    stack_land_laser_detect_node = StackLandLaserDetectNode(laser_input_queue, laser_output_queue)

    # 启动激光点云处理线程
    laser_worker = LaserDetectWorker(
        laser_input_queue=laser_input_queue,
        laser_output_queue=laser_output_queue,
        device_ids=[40, 41, 42, 43, 44, 45],
    )
    laser_worker.start()
    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(stack_land_laser_detect_node, freq=0.05, spin_interval=0)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"stack_land_laser_detect_node启动失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 确保节点销毁时上报异常
        try:
            # 停止保存服务
            if stack_land_laser_detect_node.laser_save_service is not None:
                stack_land_laser_detect_node.laser_save_service.stop()
            stack_land_laser_detect_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()

        for q in [laser_input_queue, laser_output_queue]:
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass

        if laser_worker.is_alive():
            laser_worker.join(timeout=2)
            laser_worker.kill()