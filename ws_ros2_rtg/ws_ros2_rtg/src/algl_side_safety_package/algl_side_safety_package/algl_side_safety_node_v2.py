from multiprocessing import Queue
import multiprocessing
import os
import time
import traceback
from typing import Any

import cv2
import numpy as np
from algl_side_safety_package.data_base import SideSafetyResult, LockResult, CabinSmashResult, TruckLiftResult, DebugImageData, TruckLiftLidarResult
from algl_side_safety_package.services.lock_service import LockService
from algl_side_safety_package.services.cabin_smash_service import CabinSmashService
from algl_side_safety_package.services.truck_lift_service import TruckLiftService
from algl_side_safety_package.services.debug_service import DebugService
from algl_side_safety_package.workers.process_truck_bed_height import TruckBedHeightProcess
from algl_side_safety_package.workers.process_truck_lift import TruckLiftProcess
from algl_side_safety_package.services.truck_lift_lidar_service import TruckLiftLidarService
import rclpy
from rclpy.publisher import Publisher
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig

from rtg_common_package.base.unified_inference_client_base import UnifiedInferenceClientBase
from rtg_dao_package.entity import ModelConfig
from action_msgs.srv import CancelGoal

from rtg_common_package.action_util import OnnxDetectionResult
from rtg_common_package.ros_server_client import FixedImageRequestContext
from rtg_common_package.action_util import ActionUtil
from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from rtg_algorithm_interfaces.action import StreamAction
from rtg_common_package.ros_action_client import FailedReasonEnum, CancelReasonEnum

from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rclpy.qos import qos_profile_sensor_data
from rtg_algorithm_interfaces.msg import ExecStatusMsg, TruckDetectMsg, SideSafetyMsg, RecognizeResult, ImageData, FixedFrameId
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from rtg_common_package.data_objects.enums.rtg_enum import SpreaderSizeEnum
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header
import copy
import random
from collections import deque
from rtg_common_package.lidar_utils import pc2_to_ndarray

SideResultType = LockResult | CabinSmashResult | TruckLiftResult

class SideSafetyNode(UnifiedInferenceClientBase[AlglSideSafetyConfig]):
    
    def __init__(self,
                 lift_det_queue: Queue, 
                 lift_res_queue: Queue, 
                 bed_height_det_queue: Queue, 
                 bed_height_res_queue: Queue):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(5))

        self.device_name_map = {item.id: item.name for item in self.enabled_device_list}

        self.debug_root_dir = "./debug_img_save/side_safety_v2"
        self.debug_service = DebugService(self.ALGL_CONFIG, self.debug_root_dir, self.device_name_map, self.logger)
        self.lock_service = LockService(self.ALGL_CONFIG, self.logger)
        self.cabin_smash_service = CabinSmashService(self.ALGL_CONFIG, self.logger)
        self.truck_lift_service = TruckLiftService(self.ALGL_CONFIG, self.logger)
        self.truck_lift_lidar_service = TruckLiftLidarService(lift_det_queue, lift_res_queue, bed_height_det_queue, bed_height_res_queue,self.ALGL_CONFIG, self.logger)

        # 相机ID、雷达ID与key映射
        self.device_key_map = {
            14: [25, 6],
            15: [26, 7],
            16: [27, 8],
            17: [28, 9]
        }

        self.camera_ids: set[int] = set()
        self.lidar_ids: set[int] = set()
        self.side_res_dict: dict[int, SideSafetyResult] = {}

        # PLC 状态参数
        self.plc_spreader_size: str | Any = None
        self.plc_hoist_height: float = 20.0
        self.plc_trolley_pos: float = 0.0
        self.plc_spreader_landed: bool = False
        self.plc_spreader_locked: bool = False
        self.plc_spreader_unlocked: bool = False

        # 集卡检测参数
        self.truck_direction: str = "none"  # left=左 right=右 none=未知
        self.task_truck_type: str = ""  # 任务集卡类型

        self._init_exec_status_subscriber()
        self._init_truck_detect_subscriber()
        qos_profile_sensor_data.depth=1

        # 最新的雷达数据缓存，用于与视觉结果的时空匹配，key为map_id，value为PointCloud2消息
        self.latest_lidar_pts_dict: dict[int, deque[np.ndarray]] = {}
        # 重置检测结果计数，用于发送未检测结果时的默认值发送，key为map_id，value为PointCloud2消息
        self.reset_res_count_dict: dict[int, int] = {}
        self.reset_res_max_count = 10
        # 同一state组合最多连续发送次数，超过后停止发送直到state发生变化
        self.max_same_state_publish_count = 20
        self.last_state_signature_dict: dict[int, tuple[int, int, int, int]] = {}
        self.same_state_publish_count_dict: dict[int, int] = {}
        self.side_res_publisher: Publisher = self.create_publisher(
            msg_type=SideSafetyMsg,
            topic="/algl/SideSafetyMsg",
            qos_profile=qos_profile_sensor_data
        )

        self.action_timer = self.create_timer(
            timer_period_sec=0.05, 
            callback=self._action_timer_callback,
            callback_group = MutuallyExclusiveCallbackGroup()
        )
        self.truck_lift_lidar_timer = self.create_timer(0.05, self._truck_lift_lidar_timer_callback)
        self.detect_res_timer = self.create_timer(0.1, self._detect_res_timer_callback)
    
    def _action_timer_callback(self):
        try:
            # 锁钮检测action启动和关闭
            if self._is_start_lock_detect():
                if not self.action_dict[ModelEnum.SIDE_SAFE_DET].is_active:
                    self.action_dict[ModelEnum.SIDE_SAFE_DET].request_action(self.camera_ids)
            else:
                if self.action_dict[ModelEnum.SIDE_SAFE_DET].is_active:
                    self.action_dict[ModelEnum.SIDE_SAFE_DET].cancel_action()
                    self._reset_action_cache(ModelEnum.SIDE_SAFE_DET)

            # 车头防砸检测action启动和关闭
            if self._is_start_cabin_smash_detect():
                if not self.action_dict[ModelEnum.SIDE_CABIN_DET].is_active:
                    self.action_dict[ModelEnum.SIDE_CABIN_DET].request_action()
            else:
                if self.action_dict[ModelEnum.SIDE_CABIN_DET].is_active:
                    self.action_dict[ModelEnum.SIDE_CABIN_DET].cancel_action()
                    self._reset_action_cache(ModelEnum.SIDE_CABIN_DET)

            # 集卡防吊起检测action启动和关闭
            if self._is_start_truck_lift_detect():
                if not self.action_dict[ModelEnum.SIDE_TRUCK_LIFT_DET].is_active:
                    self.action_dict[ModelEnum.SIDE_TRUCK_LIFT_DET].request_action(self.camera_ids)
            else:
                if self.action_dict[ModelEnum.SIDE_TRUCK_LIFT_DET].is_active:
                    self.action_dict[ModelEnum.SIDE_TRUCK_LIFT_DET].cancel_action()
                    self._reset_action_cache(ModelEnum.SIDE_TRUCK_LIFT_DET)
        except Exception as e:
            self.logger.error(f"Failed in action timer callback: {traceback.format_exc()}")

    def _truck_lift_lidar_timer_callback(self):
        try:
            # 检查并更新雷达防吊起检测结果
            self.truck_lift_lidar_service.check_bed_height_detect_result()
            self.truck_lift_lidar_service.check_lift_detect_result()
            # 根据雷达检测结果更新SideSafetyResult
            for lidar_id in self.lidar_ids:
                map_key = self._init_side_res(lidar_id)
                if map_key is None:
                    continue
                
                side_res = self.side_res_dict[map_key]
                if lidar_id in self.truck_lift_lidar_service.lift_res_dict:
                    lidar_lift_result = TruckLiftLidarResult(
                        frame_id=FixedFrameId(),
                        device_id=lidar_id,
                        stamp_ns=int(time.time() * 1e9),
                        state=self.truck_lift_lidar_service.lidar_lift_state.get(lidar_id, 0),
                        lift_res_dict=self.truck_lift_lidar_service.lift_res_dict.get(lidar_id, ())
                    )       
                    side_res.truck_lift_lidar_result = lidar_lift_result
                else:
                    side_res.truck_lift_lidar_result = None

        except Exception as e:
            self.logger.error(f"Failed in truck lift lidar timer callback: {traceback.format_exc()}")

    def _detect_res_timer_callback(self):
        try:
            for map_key in self.side_res_dict.keys():
                if map_key not in self.reset_res_count_dict:
                    self.reset_res_count_dict[map_key] = self.reset_res_max_count

                # 如果检测未启动，清空对应结果，避免过期数据影响判断;
                # 集卡防吊起雷达数据在_truck_lift_lidar_timer_callback中清理
                if not self._is_start_lock_detect():
                    self.side_res_dict[map_key].lock_result = None

                if not self._is_start_cabin_smash_detect():
                    self.side_res_dict[map_key].cabin_smash_result = None

                if not self._is_start_truck_lift_detect():
                    self.side_res_dict[map_key].truck_lift_result = None

                device_result = self.side_res_dict[map_key]
                lock_result = device_result.lock_result
                cabin_smash_result = device_result.cabin_smash_result
                truck_lift_result = device_result.truck_lift_result
                truck_lift_lidar_result = device_result.truck_lift_lidar_result

                # 四类检测结果state签名，用于抑制重复发送
                state_signature = (
                    lock_result.state if lock_result is not None else -1,
                    cabin_smash_result.state if cabin_smash_result is not None else -1,
                    truck_lift_result.state if truck_lift_result is not None else -1,
                    truck_lift_lidar_result.state if truck_lift_lidar_result is not None else -1,
                )
                
                # 如果所有结果都为None，说明检测未启动或无结果，根据计数器决定是否继续发送默认值
                if not lock_result and not cabin_smash_result \
                    and not truck_lift_result and not truck_lift_lidar_result:
                    if self.reset_res_count_dict[map_key] > 0:
                        self.reset_res_count_dict[map_key] -= 1
                    else:
                        continue
                else:
                    self.reset_res_count_dict[map_key] = self.reset_res_max_count

                last_signature = self.last_state_signature_dict.get(map_key)
                if last_signature == state_signature:
                    sent_count = self.same_state_publish_count_dict.get(map_key, 0)
                    if sent_count >= self.max_same_state_publish_count:
                        continue
                    self.same_state_publish_count_dict[map_key] = sent_count + 1
                else:
                    self.last_state_signature_dict[map_key] = state_signature
                    self.same_state_publish_count_dict[map_key] = 1

                anti_truck_canbin_smash = 0
                # 集卡防吊起结果只要有一设备为1，就认为有危险
                anti_truck_lift = self._get_anti_truck_lift_result()

                container_lock =  RecognizeResult()
                container_lock.item = 'container_lock'
                container_lock.state = 0
                container_lock.confident = 0.0
                container_lock.result = "0" 

                if lock_result is not None:
                    container_lock.state = lock_result.state
                    container_lock.confident = max((obj.score for obj in lock_result.lock_buttons), default=0.0)
                    container_lock.result = "1" if lock_result.state == 1 else "0"
                    if lock_result.image_path_data is not None:
                        container_lock.images = []
                        image_data = ImageData()
                        image_data.image = lock_result.image_path_data.relative_img_path
                        image_data.datetime = lock_result.image_path_data.datetime
                        container_lock.images.append(image_data) 
                
                if cabin_smash_result is not None:
                    anti_truck_canbin_smash = cabin_smash_result.state

                msg = SideSafetyMsg()
                msg_header = Header()
                msg_header.stamp = self.get_clock().now().to_msg()
                msg_header.frame_id = f"SideSafeMsg_{map_key}"
                msg.header = msg_header
                msg.container_lock = container_lock
                msg.anti_truck_canbin_smash = anti_truck_canbin_smash
                msg.anti_truck_lift = anti_truck_lift
                msg.res_key = str(map_key)

                self.side_res_publisher.publish(msg)
                self.logger.info(f"Published SideSafetyMsg: {msg}")
        except Exception as e:
            self.logger.error(f"Failed in detect result timer callback: {traceback.format_exc()}")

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
        # self.task_truck_type = msg.truck_type 
        self.truck_lift_lidar_service.update_exec_status(msg)
    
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
        self.truck_direction = msg.truck_direction.result
        self.task_truck_type = msg.truck_type.result  # 识别到的集卡类型
        self.truck_lift_lidar_service.update_truck_detect_data(msg)

    def _plc_callback(self, msg: PlcMsg):
        try:
            if msg is None:
                self.logger.warning("Received None PLC message")
                return
            
            if msg.spreader_20f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_20.value
                self.camera_ids = {26, 27}
                self.lidar_ids = {7, 8}
            elif msg.spreader_40f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_40.value
                self.camera_ids = {25, 28}
                self.lidar_ids = {6, 9}
            elif msg.spreader_45f:
                self.plc_spreader_size = SpreaderSizeEnum.SIZE_45.value
                self.camera_ids = {25, 28}
                self.lidar_ids = {6, 9}
            
            self.plc_hoist_height = msg.hoist_height
            self.plc_trolley_pos = msg.trolley_pos
            self.plc_spreader_landed = msg.spreader_landed
            self.plc_spreader_locked = msg.spreader_lock
            self.plc_spreader_unlocked = msg.spreader_unlock

            self.truck_lift_lidar_service.update_plc_data(msg, list(self.lidar_ids))  
        except Exception as e:
            self.logger.error(traceback.format_exc())
    
    def _lidar_callback(self, msg: PointCloud2, id: int):
        try:
            if id not in self.lidar_ids:
                return
            
            self.truck_lift_lidar_service.update_lidar_data(msg, id)

            map_key = next((k for k, v in self.device_key_map.items() if id in v), None)
            if map_key is not None:
                if map_key not in self.latest_lidar_pts_dict:
                    self.latest_lidar_pts_dict[map_key] = deque(maxlen=10)
                self.latest_lidar_pts_dict[map_key].append(pc2_to_ndarray(msg))
        except Exception as e:
            self.logger.error(traceback.format_exc())

    def _feed_action_feedback(self, detect_result_dict: dict[int, OnnxDetectionResult], model_config: ModelConfig):
        try:
            model = ModelEnum(model_config.name)
            match model:
                case ModelEnum.SIDE_SAFE_DET:
                    self._action_lock_callback(model, list(detect_result_dict.values()))
                case ModelEnum.SIDE_CABIN_DET:
                    self._action_cabin_smash_callback(model, list(detect_result_dict.values()))
                case ModelEnum.SIDE_TRUCK_LIFT_DET:
                    self._action_truck_lift_callback(model, list(detect_result_dict.values()))
                case _:
                    self.logger.warning(f"feed_action_feedback with unknown model: {model}")

            self._request_image()
        except Exception as e:
            self.logger.error(f"Failed to feed action feedback: {traceback.format_exc()}")

    def _on_action_done(self, result: StreamAction.Result, model_config: ModelConfig) -> None:
        model = ModelEnum(model_config.name)
        self._reset_action_cache(model)

    def _on_action_cancel(self, response: CancelGoal.Response, cancel_reason: CancelReasonEnum, model_config: ModelConfig) -> None:
        model = ModelEnum(model_config.name)
        self._reset_action_cache(model)

    def _on_action_fail(self, error_msg: str, failed_reason: FailedReasonEnum, model_config: ModelConfig) -> None:
        model = ModelEnum(model_config.name)
        self._reset_action_cache(model)

    def _on_image_response(self, img: np.ndarray, ctx: FixedImageRequestContext, **kwargs: Any):
        """
        异步图像响应回调处理
        
        :param self: self
        :param img: 图像数据
        :type img: np.ndarray
        :param ctx: 请求上下文
        :type ctx: FixedImageRequestContext
        :param kwargs: 其他参数，包括模型类型、设备ID等
        :type kwargs: Any
        """
        frame_id = ActionUtil.extract_frame_id(ctx.frame_id)
        device_id =  ctx.cam_id
        lock_result: LockResult | None = kwargs.get("lock_result", None)
        cabin_smash_result: CabinSmashResult | None = kwargs.get("cabin_smash_result", None)
        truck_lift_result: TruckLiftResult | None = kwargs.get("truck_lift_result", None)

        try:
            if lock_result is not None and lock_result.image_path_data is not None:
                img_path = lock_result.image_path_data.img_path
                if not os.path.exists(img_path):
                    self.debug_service._draw_lock_result(img, lock_result)
                    cv2.imwrite(img_path, img)
                    self.logger.info(f"save lock image，path: {img_path}")

            if lock_result is not None or cabin_smash_result is not None or truck_lift_result is not None:
                self.debug_service.append_image(DebugImageData(
                    device_id=str(device_id),
                    img=img,
                    lock_result=lock_result,
                    cabin_smash_result=cabin_smash_result,
                    truck_lift_result=truck_lift_result
                ))

        except Exception as e:
            self.logger.debug(f"Failed to Process Image Response: {traceback.format_exc()}")       

    def _action_lock_callback(self, model:ModelEnum,  results: list[OnnxDetectionResult]):
        try:
            for result in results:
                map_key = self._init_side_res(result.device_id)
                if map_key is None:
                    continue

                self.lock_service.lock_process(result)
                lock_result = self.lock_service.get_compact_result(result.device_id)

                # 雷达数据处理
                if lock_result.state == 1 and map_key in self.latest_lidar_pts_dict:
                    for lock_button in lock_result.lock_buttons:
                        if random.random() < 0.25:
                            lock_result.lidar_lock_buttons.append(copy.deepcopy(lock_button))
                    
                    if len(lock_result.lidar_lock_buttons) > 0:
                        # 融合的雷达数据
                        lock_result.lidar_key = map_key
                        lock_result.lidar_pts = np.vstack([np.asarray(pcd) for pcd in self.latest_lidar_pts_dict[map_key]])
                        self.logger.warning(f"锁按雷达检测, 雷达=L{map_key}, 锁钮数量={len(lock_result.lidar_lock_buttons)}")

                self.side_res_dict[map_key].lock_result = lock_result

                if lock_result.state == 1:
                    process_time = (time.time() - (result.stamp_ns / 1e9))*1000
                    self.logger.warning(f"锁按钮视觉检测, 相机={self._get_device_name(result.device_id)}, 锁钮数量={len(lock_result.lock_buttons)}, 锁孔数量={len(lock_result.keyholes)}, 最终耗时={process_time:.4f}ms")
        except Exception as e:
            self.logger.error(f"Failed to Process Lock Buton Action Callback: {traceback.format_exc()}")
            return
        
    def _action_cabin_smash_callback(self, model:ModelEnum,  results: list[OnnxDetectionResult]):
        try:
            plc_spreader_size = self.plc_spreader_size
            truck_direction = self.truck_direction
            if plc_spreader_size is None:
                self.logger.warning("PLC spreader size is None, cannot process cabin smash result")
                return
            
            for result in results:
                map_key = self._init_side_res(result.device_id)
                if map_key is None:
                    continue

                self.cabin_smash_service.cabin_smash_process(result, plc_spreader_size, truck_direction)
                cabin_smash_result = self.cabin_smash_service.get_compact_result(result.device_id)
                self.side_res_dict[map_key].cabin_smash_result = cabin_smash_result

                if cabin_smash_result.state == 1:
                    process_time = (time.time() - (result.stamp_ns / 1e9))*1000
                    for truck_offset in cabin_smash_result.truck_offsets:
                        x1, x2, x_range_l, x_range_r = truck_offset
                        self.logger.warning(f"集卡车头防砸视觉检测, 相机={self._get_device_name(result.device_id)}, xpos={x1}-{x2}, xrange={x_range_l}-{x_range_r}, plc_spreader_size={plc_spreader_size}, truck_direction={truck_direction}, 最终耗时={process_time:.4f}ms")
        except Exception as e:
            self.logger.error(f"Failed to Process Truck Cabin Smash Action Callback: {traceback.format_exc()}")
            return
    
    def _action_truck_lift_callback(self, model:ModelEnum,  results: list[OnnxDetectionResult]):
        try:
            for result in results:
                map_key = self._init_side_res(result.device_id)
                if map_key is None:
                    continue

                self.truck_lift_service.truck_lift_process(result)
                truck_lift_result = self.truck_lift_service.get_compact_result(result.device_id)
                self.side_res_dict[map_key].truck_lift_result = truck_lift_result

                if truck_lift_result.state == 1:
                    process_time = (time.time() - (result.stamp_ns / 1e9))*1000
                    extra_info = ""
                    for track in truck_lift_result.tracks:
                        extra_info += f"\n类别：{track.class_name}, 置信度：{track.score:.2f}, 分离高度：{track.displacement:.2f}m; "
                    # self.logger.warning(f"集卡防吊视觉起检测, 相机={self._get_device_name(result.device_id)}, 最终耗时={process_time:.4f}ms {extra_info}")
        except Exception as e:
            self.logger.error(f"Failed to Process Truck Lift Action Callback: {traceback.format_exc()}")
            return

    def _init_side_res(self, device_id: int) -> int | None:
        key = next((k for k, v in self.device_key_map.items() if device_id in v), None)
        if key is not None and key not in self.side_res_dict:
            self.side_res_dict[key] = SideSafetyResult(
                lock_result=None,
                cabin_smash_result=None,
                truck_lift_result=None,
                truck_lift_lidar_result=None
            )
        return key

    def _is_start_truck_lift_detect(self) -> bool:
        is_otk_condition = self.truck_lift_lidar_service._is_otk_condition_met()
        is_locked = self.truck_lift_lidar_service.plc_spreader_locked
        
        if not (is_otk_condition and is_locked):
            return False
        
        if self.truck_lift_lidar_service.grab_state == 2 \
                and self.plc_trolley_pos < 1.5 \
                and self.plc_hoist_height < 5.8:
            return True
        return False

    def _is_start_cabin_smash_detect(self) -> bool:
        if self.plc_spreader_size is not None and self.plc_trolley_pos < 4.5:
            return True
        return False

    def _is_start_lock_detect(self) -> bool:
        # 吊具尺寸判断
        if self.plc_spreader_size is None:
            return False
        # 只有内集卡才会装箱底锁钮（先用作业任务信息里的集卡类型 ExecStatusMsg.truck_type）
        if self.task_truck_type != "ITK":
            return False
        # 快要抓到集装箱时进行，车道侧（起升高度<5.8m，小车位置<1.5m） | 吊具带箱（有着箱或者闭锁信号）
        if not ((self.plc_trolley_pos < 1.5) and (self.plc_hoist_height < 5.8) and \
                (self.plc_spreader_landed or self.plc_spreader_locked)):
            return False
        return True

    def _collect_valid_results(self, device_result: SideSafetyResult) -> list[tuple[str, SideResultType]]:
        result_items: tuple[tuple[str, SideResultType | None], ...] = (
            ("lock_result", device_result.lock_result),
            ("cabin_smash_result", device_result.cabin_smash_result),
            ("truck_lift_result", device_result.truck_lift_result),
        )

        valid_results: list[tuple[str, SideResultType]] = []
        for result_name, result in result_items:
            if result is None or result.state == 0:
                continue
            if not ActionUtil.extract_frame_id(result.frame_id):
                continue
            valid_results.append((result_name, result))

        return valid_results

    def _build_latest_request_payload(self, device_result: SideSafetyResult) -> tuple[FixedFrameId, dict[str, SideResultType]] | None:
        valid_results = self._collect_valid_results(device_result)
        if not valid_results:
            return None

        latest_stamp_ns = max(result.stamp_ns for _, result in valid_results)
        threshold_ns = latest_stamp_ns - 100_000_000  # 排除早于最新100ms的结果
        recent_results = [(name, result) for name, result in valid_results if result.stamp_ns >= threshold_ns]
        if not recent_results:
            return None

        _, latest_result = max(recent_results, key=lambda item: item[1].stamp_ns)
        return latest_result.frame_id, {name: result for name, result in recent_results}

    def _request_image(self):
        """每个设备按最新stamp_ns请求图像，并过滤掉早于最新100ms的旧结果"""
        for map_key, device_result in self.side_res_dict.items():
            payload = self._build_latest_request_payload(device_result)
            if payload is None:
                continue

            device_id = device_result.lock_result.device_id if device_result.lock_result is not None else \
                      device_result.cabin_smash_result.device_id if device_result.cabin_smash_result is not None else \
                      device_result.truck_lift_result.device_id if device_result.truck_lift_result is not None else None
            
            if device_id is None:
                continue

            frame_id, extra = payload
            lock_result = extra.get("lock_result")
            is_concurrency = isinstance(lock_result, LockResult) and lock_result.image_path_data is not None

            # 仅在有存图需求或开启debug模式时才请求图片
            if not (is_concurrency or self.ALGL_CONFIG.DEBUG):
                continue

            self.image_cli.request_image(
                frame_id=frame_id,
                cam_id=device_id,
                need_rectify=True,
                is_concurrency=is_concurrency,
                **extra,
            )
    
    def _reset_action_cache(self, model: ModelEnum):
        match model:
            case ModelEnum.SIDE_SAFE_DET:
                self.lock_service.clear_cache()
                self.latest_lidar_pts_dict.clear()
                for result in self.side_res_dict.values():
                    result.lock_result = None
            case ModelEnum.SIDE_CABIN_DET:
                self.cabin_smash_service.clear_cache()
                for result in self.side_res_dict.values():
                    result.cabin_smash_result = None
            case ModelEnum.SIDE_TRUCK_LIFT_DET:
                self.truck_lift_service.clear_cache()
                for result in self.side_res_dict.values():
                    result.truck_lift_result = None

    def _get_anti_truck_lift_result(self) -> int:
        anti_truck_lift = 0
        trigger_source = []
        for map_key, result in self.side_res_dict.items():
            truck_lift_result = result.truck_lift_result
            truck_lift_lidar_result = result.truck_lift_lidar_result
            if truck_lift_result is not None or truck_lift_lidar_result is not None:            
                if truck_lift_result is not None and truck_lift_result.state == 1:
                    anti_truck_lift = 1
                    trigger_source.append(f"视觉(C{map_key})")
                if truck_lift_lidar_result is not None and truck_lift_lidar_result.state == 1:
                    anti_truck_lift = 1
                    trigger_source.append(f"激光雷达(L{map_key})")
        if len(trigger_source) > 0:
            self.logger.warning(f"[防吊起风险] 触发来源: {', '.join(trigger_source)}")   
        return anti_truck_lift
    
    def _get_device_name(self, device_id: int) -> str:
        return self.device_name_map.get(device_id, f"device({device_id})")
    
def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    multiprocessing.set_start_method('spawn')
    
    rclpy.init(args=args)
    logger = node.get_logger("side_safety_node")

    # 集卡防吊起检测队列
    lift_det_queue = multiprocessing.Queue(maxsize=4)
    lift_res_queue = multiprocessing.Queue(maxsize=4)

    # 车板高度检测队列
    bed_height_det_queue = multiprocessing.Queue(maxsize=4)
    bed_height_res_queue = multiprocessing.Queue(maxsize=4)

    # 启动集卡防吊起检测进程
    truck_lift_worker = TruckLiftProcess(input_queue=lift_det_queue, lift_res_queue=lift_res_queue)
    truck_lift_worker.start()

    # 启动车板高度检测进程
    bed_height_worker = TruckBedHeightProcess(input_queue=bed_height_det_queue, output_queue=bed_height_res_queue)
    bed_height_worker.start()

    side_safety_node = SideSafetyNode(lift_det_queue, lift_res_queue, bed_height_det_queue, bed_height_res_queue)
    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
        executor = CustomMultiThreadedExecutor()
        executor.add_node(side_safety_node)
        executor.spin()
    except KeyboardInterrupt:
        logger.warning("Caught KeyboardInterrupt, shutting down side_safety_node...")
    except ExternalShutdownException:
        logger.warning("外部请求节点关闭，side_safety_node 正常退出")
    except Exception as e:
        logger.error(f"side_safety_node启动失败: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁时上报异常
        try:
            lift_det_queue.close()
            lift_det_queue.cancel_join_thread()
            lift_res_queue.close()
            lift_res_queue.cancel_join_thread()

            bed_height_det_queue.close()
            bed_height_det_queue.cancel_join_thread()
            bed_height_res_queue.close()
            bed_height_res_queue.cancel_join_thread()
        
            if truck_lift_worker.is_alive():
                truck_lift_worker.join()
                truck_lift_worker.kill()
            
            if bed_height_worker.is_alive():
                bed_height_worker.join()
                bed_height_worker.kill()
            side_safety_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e} \n StackTrace: {traceback.format_exc()}")

        if rclpy.ok():
            rclpy.shutdown()