import threading
import time
import traceback
from algorithms_package.configs.algl_config_base import AlglGantryCollisionDetectConfig
import cv2
from rtg_common_package.lidar_utils import pc2_to_pcd
from algl_gantry_collision_detect_package.services.lidar_service import LidarService
from algl_gantry_collision_detect_package.services.camera_service import CameraService, CameraResult
from algl_gantry_collision_detect_package.services.debug_service import DebugService, DebugImageData
import rclpy
from sensor_msgs.msg import PointCloud2
from rtg_algorithm_interfaces.msg import SafetyDetectMsg, SafetyResObj
from rclpy.publisher import Publisher
import open3d as o3d
from std_msgs.msg import Header
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
import numpy as np
from typing import Any, Optional
from rclpy.qos import qos_profile_sensor_data
import os
from .collision_det_info import obj_info, object_device_type
import copy
from algorithms_package.algl_utils.ImageProcess import ImageProcess
from rtg_algorithm_interfaces.msg import FixedFrameId

from rtg_common_package.base.unified_inference_client_base import UnifiedInferenceClientBase
from rtg_dao_package.entity import DeviceTypeEnum, ModelConfig
from action_msgs.srv import CancelGoal

from rtg_common_package.action_util import OnnxDetectionResult
from rtg_common_package.ros_server_client import FixedImageRequestContext
from rtg_common_package.action_util import ActionUtil
from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from rtg_algorithm_interfaces.action import StreamAction
from rtg_common_package.ros_action_client import FailedReasonEnum, CancelReasonEnum
import threading
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum

class no_person_info:
    def __init__(self, latest_time: float = 0.0, obj_info:obj_info = obj_info(1)):
        self.latest_time = latest_time
        self.obj_info = obj_info

class GantryCollisionDetectNode(UnifiedInferenceClientBase[AlglGantryCollisionDetectConfig]):
    def __init__(self):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(2))

        self.device_name_map = {item.id: item.name for item in self.enabled_device_list}
        
        self.lidar_service = LidarService(self.ALGL_CONFIG, window_size=4)
        self.camera_service = CameraService(self.ALGL_CONFIG, self.logger)
        self.debug_service = DebugService(self.ALGL_CONFIG, self.device_name_map, logger=self.logger)
        self.image_process = ImageProcess()

        # 设备匹配信息存储
        self.match_obj_info: dict[int, obj_info] = {}
        self.match_obj_info_lock = threading.Lock()
        # 融合后区域匹配信息存储
        self.fused_obj_info: dict[int, obj_info] = {}
        self.fused_obj_info_lock = threading.Lock()
        # 复位消息连续发送控制
        self.reset_message_count = {}  # 记录每个区域复位消息的连续发送计数

        # 雷达zone状态管理 - 新的时间戳机制
        self.device_zone1_last_time = {}  # 记录每个设备zone1的最后时间戳
        self.device_zone2_last_time = {}  # 记录每个设备zone2的最后时间戳
        self.device_has_object_last_time = {}  # 记录每个设备has_object的最后时间戳（粘滞机制）

        # 图像保存配置
        self.save_root = "/data/rtg_pic"  # 图像保存根目录
        self.is_request_save_image = False  # 是否正在请求保存图像

        qos_profile_sensor_data.depth = 1
        self.gantry_col_det_publisher: Publisher = self.create_publisher(
            msg_type=SafetyDetectMsg, topic="/algl/GantryColDetMsg", qos_profile=qos_profile_sensor_data
        )

        # 临时引入日志模块，后续优化为统一日志管理
        from loguru._logger import Logger as _Logger
        from rtg_common_package.loggers.logger_utils import create_global_logger
        self.logger: _Logger = create_global_logger(
            log_format=self.ALGL_CONFIG.LOG_FORMAT,
            log_level=self.ALGL_CONFIG.LOG_LEVEL,
            log_sink= "./node_logs/algl_gantry_collision_detect_node/algl_gantry_collision_detect_node_v2.log",
            log_rotation=self.ALGL_CONFIG.LOG_ROTATION,
            log_retention=self.ALGL_CONFIG.LOG_RETENTION,
        )

        self.area_no_person_and_send_time: dict[int, no_person_info]  = {}#每个区域人员检测基本情况
        self.update_area_no_person_and_send_time_lock = threading.Lock() #更新area_no_person_and_send_time锁

        # 遮挡检测
        self.occlusion_frame_counter: dict[int, int] = {}
        # 用于记录每个设备是否已经处于“遮挡激活”状态（防止重复上报）
        self.is_occlusion_active: dict[int, bool] = {} 
        # 配置连续遮挡多少帧才触发报警/保存
        self.occlusion_trigger_threshold = 3
        # cb_group = MutuallyExclusiveCallbackGroup()
        self.exception_report_timer = self.create_timer(
            timer_period_sec=0.5,
            callback=self._report_exception_callback,
            # callback_group=cb_group
        )
        
        self.lidar_device_map ={
            10: "L18",
            11: "L19",
            36: "L20",
            37: "L21"
        }
        
        
        self._start()

    def _start(self):
        # 初始化每个设备的匹配对象（device_id -> obj_info）
        for item in self.ALGL_CONFIG.DEVICE_2_AREA.keys():
            area_code = self.ALGL_CONFIG.DEVICE_2_AREA[item]
            self._init_fused_object(area_code)
            self.area_no_person_and_send_time[area_code] = no_person_info(0.0, obj_info(area_code))
            
            device_id = int(item)
            device_config = next((obj for obj in self.enabled_device_list if obj.id == device_id), None)
            if device_config is not None:
                device_type = object_device_type.CAMERA if device_config.type == DeviceTypeEnum.CAMERA else object_device_type.LIDAR
                self.match_obj_info.update({device_id: obj_info(area_code, device_type=device_type)})
                self.logger.info(f"Initialized match object for device_id: {device_id}, area_code: {area_code}, device_type: {device_type}")
        
        for i in range(0, 6):
            for area_code in set(self.ALGL_CONFIG.DEVICE_2_AREA.values()):         
                # 初始化时发送融合结果，清空防撞信息 
                self._send_fused_det_msg(area_code)
                time.sleep(0.1)

        # 请求防撞和分割模型动作，大车防撞只要启动节点就开启检测
        self.action_dict[ModelEnum.GANTRY_COLLISION].request_action(self.ALGL_CONFIG.DET_CROP_DICT)
        self.action_dict[ModelEnum.GANTRY_COLLISION_SEG].request_action(self.ALGL_CONFIG.SEG_CROP_DICT)

        #定时发送无人消息，为了能很快复位
        self.send_no_person_message_timer = self.create_timer(1, self.send_no_person_message)
    
    def _feed_action_feedback(self, detect_result_dict: dict[int, OnnxDetectionResult], model_config: ModelConfig):
        model = ModelEnum(model_config.name)
        match model:
            case ModelEnum.GANTRY_COLLISION | ModelEnum.GANTRY_COLLISION_SEG:
                self._action_collision_callback(model, list(detect_result_dict.values()))
            case _:
                self.logger.warning(f"_feed_action_feedback with unknown model: {model}")

    def _on_action_done(self, result: StreamAction.Result, model_config: ModelConfig) -> None:
        self.camera_service.clear_cache(ModelEnum(model_config.name))

    def _on_action_cancel(self, response: CancelGoal.Response, cancel_reason: CancelReasonEnum, model_config: ModelConfig) -> None:
        self.camera_service.clear_cache(ModelEnum(model_config.name))

    def _on_action_fail(self, error_msg: str, failed_reason: FailedReasonEnum, model_config: ModelConfig) -> None:
        self.camera_service.clear_cache(ModelEnum(model_config.name))

    def _on_image_response(self, img: np.ndarray, ctx: FixedImageRequestContext, **kwargs: Any):
        """
        异步图像响应回调处理，根据不同的任务类型（debug或save）进行不同的处理逻辑
        
        :param self: self
        :param img: 图像数据
        :type img: np.ndarray
        :param ctx: 请求上下文
        :type ctx: FixedImageRequestContext
        :param kwargs: 其他参数，包括模型类型、设备ID等
        :type kwargs: Any
        """
        frame_id = ActionUtil.extract_frame_id(ctx.frame_id)
        task = kwargs.get("task", "debug")
        
        try:
            if task == "debug":
                model: ModelEnum | None = kwargs.get("model", None)
                device_id = kwargs.get("device_id", 0)
                bboxes: list[tuple[int, int, int, int]] = kwargs.get("bboxes", [])

                if model is None or device_id == 0:
                    return

                crop_area: list[int] = []
                match model:
                    case ModelEnum.GANTRY_COLLISION:
                        crop_area = self.camera_service.get_det_crop_dict(device_id)
                    case ModelEnum.GANTRY_COLLISION_SEG:
                        crop_area = self.camera_service.get_seg_crop_dict(device_id)
                
                detect_area = self.camera_service.get_detect_area(model, device_id)

                if model == ModelEnum.GANTRY_COLLISION:
                    with self.match_obj_info_lock:
                        self.match_obj_info[device_id].img = img # type:ignore
                    self.debug_service.append_image(DebugImageData(
                        device_id=device_id,
                        img=img,
                        detect_area=detect_area,
                        bboxes=bboxes,
                        masks= [],
                        intersection_mask= np.array([]),
                        model=model,
                        crop_area=crop_area
                    ))
                
                if model == ModelEnum.GANTRY_COLLISION_SEG:
                    with self.match_obj_info_lock:
                        self.match_obj_info[device_id].img = img # type:ignore
                    masks: list[np.ndarray] = kwargs.get("masks", [])
                    intersection_mask=kwargs.get("intersection_mask", np.array([]))
                    self.debug_service.append_image(DebugImageData(
                        device_id=device_id,
                        img=img,
                        detect_area=detect_area,
                        bboxes=bboxes,
                        masks= masks,
                        intersection_mask=intersection_mask,
                        model=model,
                        crop_area=crop_area
                    ))
            
            if task == "save_data":
                device_id = kwargs.get("device_id", 0)
                area_code = kwargs.get("area_code", 0)
                is_enter_data = kwargs.get("is_enter_data", False)
                zone_name = kwargs.get("zone_name", "unknown_zone")
                with self.match_obj_info_lock:
                    # 更新res_img字段并触发图片保存逻辑
                    self.match_obj_info[device_id].img_res = img # type:ignore
                self._save_detect_data(ctx.stamp, device_id, area_code, is_enter_data, zone_name)
                
        except Exception as e:
            self.logger.error(f"Failed to Process Image Response: {traceback.format_exc()}")
 
    def _action_collision_callback(self, model:ModelEnum,  results: list[OnnxDetectionResult]):
        """
        防撞和分割模型检测结果回调处理
        
        :param self: self
        :param model: 模型类型
        :type model: ModelEnum
        :param results: 检测结果列表
        :type results: list[OnnxDetectionResult]
        """
        try:
            start_time = time.time()
            self.is_request_save_image = False
            for result in results:
                frame_id: str = ActionUtil.extract_frame_id(result.frame_id)
                device_id: int = result.device_id
                area_code = self._init_match_object(device_id, object_device_type.CAMERA)

                in_zone1, in_zone2 = False, False
                has_object = False

                # 检测和分割判断方式不同，其他逻辑相同
                if model == ModelEnum.GANTRY_COLLISION:
                    self.camera_service.camera_process(result)
                if model == ModelEnum.GANTRY_COLLISION_SEG:
                    self.camera_service.camera_segment_process(result)

                # 取综合结果
                camera_result: CameraResult = self.camera_service.get_compact_camera_result(device_id)
                is_new_result = True if (camera_result.frame_id == frame_id and camera_result.model == model) else False
                obj_in_area = camera_result.obj_in_area
                has_person = camera_result.has_person
                nearest_distance = camera_result.distance
                confidence = camera_result.confidence
                object_type = camera_result.object_type
                intersection_area = camera_result.intersection_area
                intersection_points = camera_result.intersection_points
                intersection_ratio = camera_result.intersection_ratio

                with self.match_obj_info_lock:
                    if obj_in_area:
                        has_object, in_zone1, in_zone2, nearest_distance = self._check_object_distance(result.frame_id, device_id, area_code, nearest_distance)
                        # 安全距离以外has_object也为False
                        if not has_object:
                            confidence = 0.0
                            object_type = ""
                    else:
                        self._check_leave_zone(result.frame_id, device_id, area_code)
                        nearest_distance = 9999.0
                        has_object = self._check_no_object_for(device_id, duration=3.0)
                        if has_object:
                            # 保持之前的距离和类型信息
                            has_person = self.match_obj_info[device_id].has_person
                            object_type = self.match_obj_info[device_id].object_type
                            in_zone1 = self.match_obj_info[device_id].in_zone1
                            in_zone2 = self.match_obj_info[device_id].in_zone2
                            confidence = self.match_obj_info[device_id].confidence
                            nearest_distance = self.match_obj_info[device_id].object_distance

            
                    self.match_obj_info[device_id].device_code_lst = [self._get_device_name(device_id)] if has_object else []
                    self.match_obj_info[device_id].area_code = area_code
                    self.match_obj_info[device_id].has_object = has_object
                    self.match_obj_info[device_id].has_person = has_person
                    self.match_obj_info[device_id].object_type = object_type
                    self.match_obj_info[device_id].position_y = nearest_distance
                    self.match_obj_info[device_id].confidence = confidence
                    self.match_obj_info[device_id].device_id = str(device_id)
                    self.match_obj_info[device_id].in_zone1 = in_zone1
                    self.match_obj_info[device_id].in_zone2 = in_zone2
                    self.match_obj_info[device_id].object_distance = nearest_distance

                if self.ALGL_CONFIG.DEBUG:
                    # in_zone1 in_zone2是检测和分割模型综合的结果，通过is_new_result减少不必要的图片请求
                    if is_new_result and (in_zone1 or in_zone2):
                        self._request_debug_image(model, result, intersection_points)
                
                if obj_in_area and not has_object:
                    self.logger.warning(f"Device {self._get_device_name(device_id)} detects object in area {area_code}, but still has_object=False due to distance {nearest_distance:.2f} m, waiting for confirmation...")
                
                with self.fused_obj_info_lock:
                    self._fuse_sensor_results(area_code)
                
                if has_object and is_new_result:
                    # 记录一下从取流到处理完成的时间
                    sed_time = result.stamp_ns / 1e9
                    keep_object_msg = "（已离开区域保持状态中）" if not obj_in_area and has_object else ""
                    self.logger.warning(f"\n相机综合检测结果 \
                                        \n设备ID: {self._get_device_name(device_id)} \
                                        \n区域代码: {area_code} \
                                        \n物体在区域内: {obj_in_area} \
                                        \n减速区域：{in_zone1} \
                                        \n停止区域：{in_zone2} \
                                        \n有物体: {has_object} \
                                        \n有行人: {has_person} \
                                        \n置信度: {confidence:.3f} \
                                        \n最近距离: {nearest_distance:.3f} m \
                                        \n相交面积: {intersection_area:.3f} \
                                        \n相交比例: {intersection_ratio:.3f} \
                                        \n物体类型: {object_type} \
                                        \n最终耗时: {(time.time() - sed_time)*1000:.3f} ms {keep_object_msg}")
            
            end_time = time.time()
            self.logger.debug(f"【{model.name}】防撞回调处理耗时: {(end_time - start_time)*1000:.3f} ms")
        except Exception as e:
            self.logger.error(f"Failed to Process Collision Action Callback: {traceback.format_exc()}")
            return

    def _lidar_callback(self, msg: PointCloud2, id: int):
        try:
            pcd = pc2_to_pcd(msg)
            if pcd is not None:
                device_id: int = id
                object_type: str = "other"
                confidence: float = 0.8
                nearest_distance: float = 9999.0
                merged_pcd: Optional[o3d.geometry.PointCloud] = None
                filtered_pcd: Optional[o3d.geometry.PointCloud] = None
                nearest_distance, merged_pcd, filtered_pcd = self.lidar_service.lidar_continuous_process(pcd, id)
                area_code = self._init_match_object(device_id, object_device_type.LIDAR)

                has_object, in_zone1, in_zone2, nearest_distance = self._check_object_distance(None, device_id, area_code, nearest_distance)  

                if nearest_distance < 30:
                    self.logger.warning(
                        f"lidar {id} det distance {nearest_distance} area {self.ALGL_CONFIG.DEVICE_2_AREA[str(id)]}"
                )
                
                with self.match_obj_info_lock:
                    self.match_obj_info[device_id].device_code_lst = [self._get_device_name(id)]
                    self.match_obj_info[device_id].area_code = area_code
                    self.match_obj_info[device_id].has_object = has_object
                    self.match_obj_info[device_id].object_type = object_type
                    self.match_obj_info[device_id].position_y = nearest_distance
                    self.match_obj_info[device_id].confidence = confidence
                    self.match_obj_info[device_id].device_id = str(device_id)
                    self.match_obj_info[device_id].in_zone1 = in_zone1
                    self.match_obj_info[device_id].in_zone2 = in_zone2
                    self.match_obj_info[device_id].object_distance = nearest_distance

                if self.ALGL_CONFIG.DEBUG:
                    self.match_obj_info[device_id].pcd = pcd
                    self.match_obj_info[device_id].pcd_res = filtered_pcd

                    if in_zone1 or in_zone2:
                        self.debug_service.append_lidar(device_id, merged_pcd, filtered_pcd)

                with self.fused_obj_info_lock:
                    self._fuse_sensor_results(area_code)
        except Exception as e:
            self.logger.error(f"Failed to Process Lidar{id} : {traceback.format_exc()}")
            return

    def _report_exception_callback(self):
        
        for device_id, pcd in self.lidar_service.get_latest():
            
            points = np.asarray(pcd.points)
            # --- 初始化 ---
            # 初始化计数器
            if device_id not in self.occlusion_frame_counter:
                self.occlusion_frame_counter[device_id] = 0
            # 初始化激活状态
            if device_id not in self.is_occlusion_active:
                self.is_occlusion_active[device_id] = False

            # --- 遮挡检测 ---
            
            
            occlusion_device = self.lidar_device_map.get(device_id)
            
            if occlusion_device is None:
                continue
            
            current_actived = self.is_occlusion_active[device_id]
            
            is_occlusion = self.lidar_service.check_occluded(points, current_actived)
            # --- 核心逻辑：帧计数与状态机 ---
            
            if current_actived:
                if not is_occlusion:
                    # 1. 如果检测不到遮挡，计数器累加
                    self.occlusion_frame_counter[device_id] -= 1
                else:
                    # 如果检测到遮挡，计数器重置
                    self.occlusion_frame_counter[device_id] = 0
            else:
                if is_occlusion:
                    # 1. 如果检测不到遮挡，计数器累加
                    self.occlusion_frame_counter[device_id] += 1
                else:
                    # 如果检测到遮挡，计数器重置
                    self.occlusion_frame_counter[device_id] = 0
                
            
            # 2. 获取当前的计数状态
            current_count = self.occlusion_frame_counter[device_id]
            
            # 标记是否满足触发条件 (计数 >= 3)
            if current_count >= self.occlusion_trigger_threshold and not current_actived:
                # 1. 标记为激活状态
                self.is_occlusion_active[device_id] = True
                
                # # 2. 保存点云 (只保存一次)
                # if self.laser_save_service is not None:
                #     try:
                #         current_time = time.localtime()
                #         hoist_height = self.plc_info.hoist_height if self.plc_info is not None else 0.0
                #         self.laser_save_service._debug_save_npy(device_id, np_points, current_time)
                #         self.logger.info(f"【触发】设备 {occlusion_device}({device_id}) 连续遮挡 {current_count} 帧，已保存点云。吊具高度: {hoist_height}m")
                #     except Exception as e:
                #         self.logger.error(f"保存遮挡点云数据失败: {traceback.format_exc()}")
                
                # 3. 上报异常
                self.exception_reporter.report_exception(ExceptionCodeEnum.E210, f"Device {occlusion_device} line of sight is obstructed")

            # 遮挡恢复 (从遮挡 -> 正常) ---
            # 条件：计数器为0 (代表当前帧无遮挡) 且 之前处于激活状态
            elif current_count <= - self.occlusion_trigger_threshold and current_actived:
                # 1. 标记为非激活状态
                self.is_occlusion_active[device_id] = False
                
                # 2. 上报恢复
                self.exception_reporter.report_exception_solved(ExceptionCodeEnum.E210, f"Device {occlusion_device} vision returns to normal")
                
                
    def _init_match_object(self, device_id: int, device_type: object_device_type) -> int:
        area_code = self.ALGL_CONFIG.DEVICE_2_AREA.get(str(device_id), 0)
        if self.match_obj_info.get(device_id) is None:
            self.match_obj_info[device_id] = obj_info(area_code, device_type)

        return area_code

    def _init_fused_object(self, area_code: int):
        if self.fused_obj_info.get(area_code) is None:
            self.fused_obj_info[area_code] = obj_info(area_code)

    def _check_object_distance(self, frame_id: FixedFrameId | None, device_id:int, area_code:int, nearest_distance:float) -> tuple[bool, bool, bool, float]:
        current_time = time.time()
        in_zone1, in_zone2 = False, False
        has_object = False

        if nearest_distance <= 5.5: 
            # 停止区处理，首次进入保存数据
            in_zone2 = True
            has_object = True
            if device_id not in self.device_zone2_last_time:
                if frame_id is not None:
                    self._request_save_image(frame_id, device_id, area_code, True, "zone2")
                else:
                    self._save_detect_data(current_time, device_id, area_code, True, "zone2")
            self.device_zone2_last_time[device_id] = current_time
            self.device_has_object_last_time[device_id] = current_time
        elif nearest_distance <= 16: 
            # 减速区处理，首次进入保存数据
            in_zone1 = True
            has_object = True
            if device_id not in self.device_zone1_last_time:
                if frame_id is not None:
                    self._request_save_image(frame_id, device_id, area_code, True, "zone1")
                else:
                    self._save_detect_data(current_time, device_id, area_code, True, "zone1")
            self.device_zone1_last_time[device_id] = current_time
            self.device_has_object_last_time[device_id] = current_time
        elif nearest_distance < 30: 
            # 其他区域有物体
            self._check_leave_zone(frame_id, device_id, area_code)
            has_object = True
        else:
            # 无物体检测到，保存离开区域数据
            self._check_leave_zone(frame_id, device_id, area_code)
            nearest_distance = 9999.0

            has_object = self._check_no_object_for(device_id, duration=3.0)

        return has_object, in_zone1, in_zone2, nearest_distance

    def _check_leave_zone(self, frame_id: FixedFrameId | None, device_id:int, area_code:int):
        # 处理减速区和停止区离开区域逻辑
        self._check_zone1_leave_zone(frame_id, device_id, area_code)
        self._check_zone2_leave_zone(frame_id, device_id, area_code)

    def _check_zone1_leave_zone(self, frame_id: FixedFrameId | None, device_id:int, area_code:int):
        # 处理减速区离开区域逻辑
        in_zone1_old =  self.match_obj_info[device_id].in_zone1
        if in_zone1_old and (device_id in self.device_zone1_last_time):
            if frame_id is not None:
                self._request_save_image(frame_id, device_id, area_code, False, "zone1")
            else:
                self._save_detect_data(time.time(), device_id, area_code, False, "zone1")
            del self.device_zone1_last_time[device_id]

    def _check_zone2_leave_zone(self, frame_id: FixedFrameId | None, device_id:int, area_code:int):
        in_zone2_old =  self.match_obj_info[device_id].in_zone2
        # 处理停止区离开区域逻辑
        if in_zone2_old and (device_id in self.device_zone2_last_time):
            if frame_id is not None:
                self._request_save_image(frame_id, device_id, area_code, False, "zone2")
            else:
                self._save_detect_data(time.time(), device_id, area_code, False, "zone2")
            del self.device_zone2_last_time[device_id]

    def _check_no_object_for(self, device_id:int, duration:float = 3.0) -> bool:
        # 清理状态（延迟3秒，防止粘滞机制）
        has_object = False
        current_time = time.time()
        if device_id in self.device_has_object_last_time:
            has_object = True
            if current_time - self.device_has_object_last_time[device_id] >= duration:
                has_object = False
                del self.device_has_object_last_time[device_id]
        else:
            has_object = False
        
        return has_object
    
    def _fuse_sensor_results(self, area_code: int):
        """
            融合逻辑：找到区域内最近距离的设备并发送消息，并控制消息发送频率，避免过于频繁的消息发布
            2026/03/12：新增object_distance_camera、object_distance_lidar字段，记录当时相机和雷达检测的距离
        """
        self._init_fused_object(area_code)

        # 获取该区域内所有设备的信息
        area_devices = [int(device_id) for device_id, device_area in self.ALGL_CONFIG.DEVICE_2_AREA.items() if device_area == area_code]

        if not area_devices:
            return

        # 挑选距离最近的相机检测结果
        best_camera_device = None
        best_camera_distance = 9999.0
        for device_id in area_devices:
            device_info = self.match_obj_info[device_id]
            if device_info.device_type == object_device_type.CAMERA and device_info.has_object and device_info.object_distance < best_camera_distance:
                best_camera_distance = device_info.object_distance
                best_camera_device = device_id

        # 挑选距离最近的雷达检测结果
        best_lidar_device = None
        best_lidar_distance = 9999.0
        for device_id in area_devices:
            device_info = self.match_obj_info[device_id]
            if device_info.device_type == object_device_type.LIDAR and device_info.has_object and device_info.object_distance < best_lidar_distance:
                best_lidar_distance = device_info.object_distance
                best_lidar_device = device_id

        # 找到最近距离的设备（从雷达和相机中选一个距离最近的）
        best_device = None
        if best_camera_device is not None and best_lidar_device is not None:
            if best_camera_distance <= best_lidar_distance:
                best_device = best_camera_device
            else:
                best_device = best_lidar_device
        elif best_camera_device is not None:
            best_device = best_camera_device
        elif best_lidar_device is not None:
            best_device = best_lidar_device

        # 更新融合结果
        fused_info = self.fused_obj_info[area_code]
        old_has_object = fused_info.has_object
        old_in_zone1 = fused_info.in_zone1
        old_in_zone2 = fused_info.in_zone2
        old_object_distance = fused_info.object_distance

        if best_device is not None:
            best_info = self.match_obj_info[best_device]
            # 复制最佳设备的信息到融合结果
            fused_info.has_object = best_info.has_object
            fused_info.has_person = best_info.has_person
            fused_info.object_distance = best_info.object_distance
            fused_info.object_distance_camera = best_camera_distance # 相机检测的距离
            fused_info.object_distance_lidar = best_lidar_distance # 雷达检测的距离
            fused_info.object_type = best_info.object_type
            fused_info.position_x = best_info.position_x
            fused_info.position_y = best_info.position_y
            fused_info.confidence = best_info.confidence
            fused_info.in_zone1 = best_info.in_zone1
            fused_info.in_zone2 = best_info.in_zone2
            fused_info.device_code_lst = best_info.device_code_lst.copy()
            fused_info.device_id = str(best_device)
        else:
            # 没有设备检测到物体，清空状态
            fused_info.has_object = False
            fused_info.has_person = False
            fused_info.object_distance = 9999.0
            fused_info.object_distance_camera = 9999.0
            fused_info.object_distance_lidar = 9999.0
            fused_info.in_zone1 = False
            fused_info.in_zone2 = False
            fused_info.device_code_lst = []

        # 消息密度控制逻辑
        should_send = False

        # 1. 状态变化时立即发送消息
        if old_in_zone1 != fused_info.in_zone1 or old_in_zone2 != fused_info.in_zone2:
            should_send = True
        
        # 2. 距离变化超过0.01m时发送消息（有bug不能不发送，相机检测距离小于雷达时）
        # if old_has_object != fused_info.has_object:
        #     self.reset_message_count[area_code] = 3
        # elif fused_info.has_object and abs(old_object_distance - fused_info.object_distance) >= 0.01:
        #     should_send = True
        if old_has_object != fused_info.has_object:
            self.reset_message_count[area_code] = 3
        elif fused_info.has_object:
            should_send = True

        # 3. 复位消息连续发送控制
        if area_code in self.reset_message_count and self.reset_message_count[area_code] > 0:
            should_send = True
            self.reset_message_count[area_code] -= 1

        self.copy_person_info(area_code, should_send)

        if should_send:
            self._send_fused_det_msg(area_code)

    def copy_person_info(self, area_code: int, should_send:bool):
        if self.fused_obj_info.get(area_code) is None:
            return

        fused_info = self.fused_obj_info[area_code]
        with self.update_area_no_person_and_send_time_lock:
            if self.area_no_person_and_send_time.get(area_code) is None:
                self.area_no_person_and_send_time[area_code]= no_person_info(0.0, obj_info(area_code))

            no_person_obj_info = self.area_no_person_and_send_time[area_code].obj_info
            no_person_obj_info.has_person = fused_info.has_person
            no_person_obj_info.device_code_lst = fused_info.device_code_lst
            no_person_obj_info.has_object = fused_info.has_object
            no_person_obj_info.object_distance = fused_info.object_distance
            no_person_obj_info.object_distance_camera = fused_info.object_distance_camera
            no_person_obj_info.object_distance_lidar = fused_info.object_distance_lidar
            no_person_obj_info.confidence = fused_info.confidence
            no_person_obj_info.in_zone1 = fused_info.in_zone1
            no_person_obj_info.in_zone2 = fused_info.in_zone2
            no_person_obj_info.object_type = fused_info.object_type
            no_person_obj_info.position_x = fused_info.position_x
            no_person_obj_info.position_y = fused_info.position_y

            if should_send == True:
                self.area_no_person_and_send_time[area_code].latest_time = time.time()

    def send_no_person_message(self):
        with self.update_area_no_person_and_send_time_lock:
            for area_code, info in self.area_no_person_and_send_time.items():
                if info.obj_info.has_person == True:
                    continue

                current_time = time.time()
                if (current_time - info.latest_time) < 2:
                    continue
            
                info.latest_time = current_time
                msg = SafetyDetectMsg()
                msg.area_code = area_code
                msg.cam_code_list = info.obj_info.device_code_lst
                msg.has_object = info.obj_info.has_object
                msg.has_person = info.obj_info.has_person
                msg.object_distance = info.obj_info.object_distance
                msg.object_distance_camera = info.obj_info.object_distance_camera
                msg.object_distance_lidar = info.obj_info.object_distance_lidar

                if info.obj_info.has_object:
                    info_msg = SafetyResObj()
                    info_msg.confidence = info.obj_info.confidence
                    info_msg.in_zone1 = info.obj_info.in_zone1
                    info_msg.in_zone2 = info.obj_info.in_zone2
                    info_msg.object_type = info.obj_info.object_type
                    info_msg.position_x = info.obj_info.position_x
                    info_msg.position_y = info.obj_info.position_y
                    msg.object_list = [info_msg]

                msg_header = Header()
                msg_header.stamp = self.get_clock().now().to_msg()

                frame_id = str(area_code) + "_" + "no_person_gantry_collision_detect"
                msg_header.frame_id = frame_id
                msg.header = msg_header

                # 发布消息
                self.gantry_col_det_publisher.publish(msg)

    def _send_fused_det_msg(self, area_code: int):
        """发送融合后的检测结果"""
        fused_info = self.fused_obj_info[area_code]

        msg = SafetyDetectMsg()
        msg.area_code = area_code
        msg.cam_code_list = fused_info.device_code_lst
        msg.has_object = fused_info.has_object
        msg.has_person = fused_info.has_person
        msg.object_distance = fused_info.object_distance
        msg.object_distance_camera = fused_info.object_distance_camera
        msg.object_distance_lidar = fused_info.object_distance_lidar

        if fused_info.has_object:
            info_msg = SafetyResObj()
            info_msg.confidence = fused_info.confidence
            info_msg.in_zone1 = fused_info.in_zone1
            info_msg.in_zone2 = fused_info.in_zone2
            info_msg.object_type = fused_info.object_type
            info_msg.position_x = fused_info.position_x
            info_msg.position_y = fused_info.position_y
            msg.object_list = [info_msg]

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = "gantry_collision_detect_frame"
        msg.header = msg_header

        # 发布消息
        self.gantry_col_det_publisher.publish(msg)
        self.logger.info(
            f"\nPublish detect message\
                \narea: {msg.area_code} \
                \ndevice: {msg.cam_code_list} \
                \ndistance: {msg.object_distance} \
                \ndistance_camera: {msg.object_distance_camera} \
                \ndistance_lidar: {msg.object_distance_lidar} \
                \nhas_object: {msg.has_object} \
                \nhas_person: {msg.has_person} \
                \nzone1: {fused_info.in_zone1} \
                \nzone2: {fused_info.in_zone2}"
        )

    def _request_save_image(self, frame_id:FixedFrameId, device_id: int, area_code: int, is_enter_data: bool=False, zone_name: Optional[str] = None):
        extra = {
            "task": "save_data",
            "device_id": device_id,
            "area_code": area_code,
            "is_enter_data": is_enter_data,
            "zone_name": zone_name,
        }
        self.image_cli.request_image(frame_id=frame_id, cam_id=device_id, need_rectify=False, **extra)
        self.is_request_save_image = True

    def _request_debug_image(self, model: ModelEnum, result: OnnxDetectionResult, intersection_points: list[np.ndarray]):
        extra = {
            "task": "debug",
            "model": model,
            "device_id": result.device_id,
            "bboxes": copy.deepcopy(result.bboxes),
            "masks": copy.deepcopy(result.masks),
            "intersection_mask": copy.deepcopy(intersection_points), # 相交的部分
        }

        # FIXME : 分割模型需要校正图像
        # need_rectify = True if model == ModelEnum.GANTRY_COLLISION_SEG else False
        need_rectify = False
        is_concurrency = True if self.is_request_save_image else False
        self.image_cli.request_image(frame_id=result.frame_id, cam_id=result.device_id, need_rectify=need_rectify, is_concurrency=is_concurrency,**extra)

    def _save_detect_data(self, current_time: float, device_id:int, area_code:int, is_enter_data: bool=False, zone_name: Optional[str] = None):
        """保存进入和离开区域的数据"""
        current_timestamp = int(current_time * 1000)
        self._save_collision_detect_data(
            self.match_obj_info[device_id].img_res,
            self.match_obj_info[device_id].pcd_res,
            device_id,
            area_code,
            current_timestamp,
            is_enter_data,
            zone_name,
        )
        
        if is_enter_data:
            self.logger.info(f"设备{device_id}进入区域{area_code}的{zone_name}，保存进入数据")
        else:
            self.logger.info(f"设备{device_id}离开区域{area_code}的{zone_name}，保存离开数据")

    def _save_collision_detect_data(
        self, img, pcd, device_id, area_code, enter_timestamp, is_enter_data=False, zone_name=None
    ):
        """
        保存检测到物体的图像和点云数据
        新的目录结构: /data/rtg_pic/DATE/algl_gantry_collision_detect_package/ZONE/DEVICEID/
        Args:
            img: 处理后的图像（相机数据，可能为None）
            pcd: 点云数据（雷达数据，可能为None）
            device_id: 设备ID
            area_code: 区域代码
            enter_timestamp: 进入事件的时间戳（进入图和离开图都使用这个时间戳）
            is_enter_data: 是否为进入数据（True=进入图，False=离开图）
            zone_name: 区域名称（zone1或zone2）
        Returns:
            saved_files: 保存的文件路径列表
            timestamp: 时间戳
        """
        try:
            from datetime import datetime

            # 获取当前日期作为目录名
            current_date = datetime.now().strftime("%Y-%m-%d")

            # 创建保存目录，按zone1和zone2分别保存
            save_dir = f"{self.save_root}/{current_date}/algl_gantry_collision_detect_package/{zone_name}/{device_id}"

            os.makedirs(save_dir, exist_ok=True)

            # 将时间戳转换为可读的时间格式（精确到秒）
            enter_datetime = datetime.fromtimestamp(enter_timestamp / 1000)
            time_str = enter_datetime.strftime("%Y%m%d_%H%M%S")

            saved_files = []
            data_type = "进入" if is_enter_data else "离开"

            # 保存图像（相机数据）
            if img is not None:
                if is_enter_data:
                    img_path = os.path.join(save_dir, f"{time_str}.jpg")
                else:
                    img_path = os.path.join(save_dir, f"{time_str}_leave.jpg")
                
                cv2.imwrite(img_path, img)
                relative_img_path = img_path.replace(self.save_root, "")
                saved_files.append(relative_img_path)
                self.logger.info(f"保存防撞检测{data_type}图像: {relative_img_path}")
            else:
                self.logger.debug(f"设备{device_id}没有图像数据，跳过图像保存")

            # 保存点云（雷达数据）
            if pcd is not None:
                if is_enter_data:
                    pcd_path = os.path.join(save_dir, f"{time_str}.pcd")
                else:
                    pcd_path = os.path.join(save_dir, f"{time_str}_leave.pcd")

                try:
                    # TODO 调试阶段不保存数据
                    # o3d.io.write_point_cloud(pcd_path, pcd)
                    pass
                except Exception as e:
                    self.logger.error(f"写入PCD文件失败: {pcd_path}, 错误: {e}")
                    return
                relative_pcd_path = pcd_path.replace(self.save_root, "")
                saved_files.append(relative_pcd_path)
                self.logger.info(f"保存防撞检测{data_type}点云: {relative_pcd_path}")
            else:
                self.logger.debug(f"设备{device_id}没有点云数据，跳过点云保存")

            return saved_files, enter_timestamp

        except Exception as e:
            self.logger.error(f"保存防撞检测数据失败: {e}")
            return [], enter_timestamp
    
    def _get_device_name(self, device_id: int) -> str:
        return self.device_name_map.get(device_id, f"device({device_id})")

def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    rclpy.init(args=args)
    logger = node.get_logger("gantry_collision_detect_node")

    gantry_collision_detect_node = GantryCollisionDetectNode()
    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
        executor = CustomMultiThreadedExecutor()
        executor.add_node(gantry_collision_detect_node)
        executor.spin()
    except KeyboardInterrupt:
        logger.warning("Caught KeyboardInterrupt, shutting down gantry_collision_detect_node...")
    except ExternalShutdownException:
        logger.warning("外部请求节点关闭，gantry_collision_detect_node 正常退出")
    except Exception as e:
        logger.error(f"gantry_collision_detect_node启动失败: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁时上报异常
        try:
            gantry_collision_detect_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()