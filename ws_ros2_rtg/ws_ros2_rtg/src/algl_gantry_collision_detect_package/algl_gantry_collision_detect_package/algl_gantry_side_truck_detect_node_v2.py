import os
import time
import traceback
from algorithms_package.configs.algl_config_base import AlglGantryCollisionDetectConfig
from algl_gantry_collision_detect_package.services.lidar_service import LidarService
from algl_gantry_collision_detect_package.services.debug_service import DebugService, DebugImageData
from algl_gantry_collision_detect_package.services.camera_side_service import CameraSideService, CameraSideResult
import cv2
import rclpy
from rtg_algorithm_interfaces.msg import SafetyDetectMsg, SafetyResObj
from rclpy.publisher import Publisher
import open3d as o3d
from std_msgs.msg import Header
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
import numpy as np
from typing import Any
from rclpy.qos import qos_profile_sensor_data
from .collision_det_info import obj_info
import copy
from rtg_algorithm_interfaces.msg import FixedFrameId

from rtg_common_package.base.unified_inference_client_base import UnifiedInferenceClientBase
from rtg_dao_package.entity import ModelConfig
from action_msgs.srv import CancelGoal

from rtg_common_package.action_util import OnnxDetectionResult
from rtg_common_package.ros_server_client import FixedImageRequestContext
from rtg_common_package.action_util import ActionUtil
from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from rtg_algorithm_interfaces.action import StreamAction
from rtg_common_package.ros_action_client import FailedReasonEnum, CancelReasonEnum

class GantrySideTruckDetectNode(UnifiedInferenceClientBase[AlglGantryCollisionDetectConfig]):
    def __init__(self):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(26))
        
        # C22矫正处理比较特殊，需按ROI裁剪图像
        self.crop_area_dict = {
            38: [200, 335, 3730, 1860],
            39: [],
        }

        self.device_name_map = {item.id: item.name for item in self.enabled_device_list}

        self.camera_side_service = CameraSideService(self.ALGL_CONFIG, self.logger)
        self.debug_service = DebugService(self.ALGL_CONFIG, self.device_name_map, logger=self.logger)

        self.side_truck_obj_info: dict[int, obj_info] = {}
        self.device_has_object_last_time = {}
        self.reset_message_count = {}  # 记录每个设备复位消息的连续发送计数

        # 图像保存配置
        self.save_root = "/data/rtg_pic"  # 图像保存根目录
        self.is_request_save_image = False  # 是否正在请求保存图像

        qos_profile_sensor_data.depth = 1
        self.gantry_side_truck_det_publisher: Publisher = self.create_publisher(
            msg_type=SafetyDetectMsg, topic="/algl/GantryColDetMsg", qos_profile=qos_profile_sensor_data
        )

        self._start()

    def _start(self):
        for item in self.ALGL_CONFIG.SIDE_DEVICE_2_AREA.keys():
            area_code=self.ALGL_CONFIG.SIDE_DEVICE_2_AREA[item]
            self.side_truck_obj_info.update({int(item): obj_info(area_code)})
            self.logger.info(f"初始化融合结果对象，区域代码: {area_code}")

        for i in range(0, 6):
            for area_code in set(self.ALGL_CONFIG.DEVICE_2_AREA.values()):
                self._send_side_truck_det_msg(self.side_truck_obj_info[int(item)])
                time.sleep(0.1)

        self.action_dict[ModelEnum.GANTRY_SIDE_TRUCK_SEG].request_action(self.crop_area_dict)

    def _feed_action_feedback(self, detect_result_dict: dict[int, OnnxDetectionResult], model_config: ModelConfig):
        model = ModelEnum(model_config.name)
        match model:
            case ModelEnum.GANTRY_SIDE_TRUCK_SEG:
                self._action_collision_callback(model, list(detect_result_dict.values()))
            case _:
                self.logger.warning(f"_feed_action_feedback with unknown model: {model}")

    def _on_action_done(self, result: StreamAction.Result, model_config: ModelConfig) -> None:
        self.camera_side_service.clear_cache()

    def _on_action_cancel(self, response: CancelGoal.Response, cancel_reason: CancelReasonEnum, model_config: ModelConfig) -> None:
        self.camera_side_service.clear_cache()

    def _on_action_fail(self, error_msg: str, failed_reason: FailedReasonEnum, model_config: ModelConfig) -> None:
        self.camera_side_service.clear_cache()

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
        task = kwargs.get("task", "debug")
        model: ModelEnum | None = kwargs.get("model", None)
        device_id = kwargs.get("device_id", 0)
        bboxes: list[tuple[int, int, int, int]] = kwargs.get("bboxes", [])
        detect_area = np.array(self.ALGL_CONFIG.SIDE_DETECT_TRUCK_AREA[str(device_id)]).reshape(-1, 2).astype(np.int32)

        try:
            if task == "debug":
                if model == ModelEnum.GANTRY_SIDE_TRUCK_SEG:
                    crop_area=self.crop_area_dict.get(device_id, [])
                    self.side_truck_obj_info[device_id].img = img # type:ignore
                    masks: list[np.ndarray] = kwargs.get("masks", [])
                    intersection_mask: np.ndarray = kwargs.get("intersection_mask", np.array([]))
                    self.debug_service.append_image(DebugImageData(
                        device_id=device_id,
                        img=img,
                        detect_area=detect_area,
                        bboxes=bboxes,
                        masks=masks,
                        intersection_mask=intersection_mask,
                        model=model,
                        crop_area=crop_area
                    ))
            if task == "save_data":
                device_id = kwargs.get("device_id", 0)
                area_code = kwargs.get("area_code", 0)
                is_enter_data = kwargs.get("is_enter_data", False)
                self._save_detect_data(ctx.stamp, img, device_id, area_code, is_enter_data)
                
        except Exception as e:
            self.logger.debug(f"Failed to Process Image Response: {traceback.format_exc()}")

    def _action_collision_callback(self, model:ModelEnum,  results: list[OnnxDetectionResult]):
        try:
            start_time = time.time()
            self.is_request_save_image = False
            for result in results:
                frame_id: str = ActionUtil.extract_frame_id(result.frame_id)
                device_id: int = result.device_id
                area_code = self._init_truck_object(device_id)
                has_object = False
                is_need_send = False

                self.camera_side_service.camera_segment_process(result)
                camera_result: CameraSideResult = self.camera_side_service.get_compact_camera_result(device_id)

                obj_in_area = camera_result.obj_in_area
                has_person = camera_result.has_person
                confidence = camera_result.confidence
                object_type = camera_result.object_type
                intersection_area = camera_result.intersection_area
                intersection_points = camera_result.intersection_points
                intersection_ratio = camera_result.intersection_ratio

                if obj_in_area:
                    has_object = True
                    is_need_send = True
                    self.reset_message_count[device_id] = 10
                    if device_id not in self.device_has_object_last_time:
                        # 发送进入图片
                        self._request_save_image(result.frame_id, device_id, area_code, True)
                    self.device_has_object_last_time[device_id] = time.time()
                else:
                    has_object = self._check_no_object_for(device_id, duration=3.0)
                    if has_object:
                        is_need_send = True
                        # 保持之前的距离和类型信息
                        has_person = self.side_truck_obj_info[device_id].has_person
                        object_type = self.side_truck_obj_info[device_id].object_type
                    else:
                        # 离开区域，清除之前的状态
                        if self.reset_message_count.get(device_id, 0) > 0:
                            is_need_send = True
                            self.reset_message_count[device_id] -= 1   

                        old_has_object = self.side_truck_obj_info[device_id].has_object
                        if old_has_object != has_object:
                            # 保持离开图片
                            self._request_save_image(result.frame_id, device_id, area_code, False)
           
                self.side_truck_obj_info[device_id].device_code_lst = [self._get_device_name(device_id)] if has_object else []
                self.side_truck_obj_info[device_id].area_code = area_code
                self.side_truck_obj_info[device_id].has_object = has_object
                self.side_truck_obj_info[device_id].has_person = has_person
                self.side_truck_obj_info[device_id].object_type = object_type
                self.side_truck_obj_info[device_id].position_y = 0.0
                self.side_truck_obj_info[device_id].confidence = confidence
                self.side_truck_obj_info[device_id].device_id = str(device_id)
                self.side_truck_obj_info[device_id].in_zone1 = False
                self.side_truck_obj_info[device_id].in_zone2 = False
                self.side_truck_obj_info[device_id].object_distance = 9999.0

                if self.ALGL_CONFIG.DEBUG:
                    if has_object:
                        self._request_debug_image(model, result, intersection_points)
                
                if is_need_send:
                    self._send_side_truck_det_msg(self.side_truck_obj_info[device_id])

                if has_object:
                    # 记录一下从取流到处理完成的时间
                    sed_time = result.stamp_ns / 1e9
                    keep_object_msg = "（已离开区域保持状态中）" if not obj_in_area and has_object else ""
                    self.logger.warning(f"\n综合判断结果 \
                                        \n设备ID: {self._get_device_name(device_id)} \
                                        \n区域代码: {area_code} \
                                        \n物体在区域内: {obj_in_area} \
                                        \n有物体: {has_object} \
                                        \n有行人: {has_person} \
                                        \n置信度: {confidence:.3f} \
                                        \n相交面积: {intersection_area:.3f} \
                                        \n相交比例: {intersection_ratio:.3f} \
                                        \n物体类型: {object_type} \
                                        \n最终耗时: {(time.time() - sed_time)*1000:.3f} ms {keep_object_msg}")
            
            end_time = time.time()
            self.logger.debug(f"【{model.name}】防撞回调处理耗时: {(end_time - start_time)*1000:.3f} ms")
        except Exception as e:
            self.logger.error(f"Failed to Process Side Truck Action Callback: {traceback.format_exc()}")
            return

    def _init_truck_object(self, device_id: int) -> int:
        area_code = self.ALGL_CONFIG.SIDE_DEVICE_2_AREA.get(str(device_id), 0)
        if self.side_truck_obj_info.get(device_id) is None:
            self.side_truck_obj_info[device_id] = obj_info(area_code)

        return area_code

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
    
    def _send_side_truck_det_msg(self, side_truck_info: obj_info):
        """发送检测结果"""
        msg = SafetyDetectMsg()
        msg.area_code = side_truck_info.area_code
        msg.cam_code_list = side_truck_info.device_code_lst
        msg.has_object = side_truck_info.has_object
        msg.has_person = side_truck_info.has_person
        msg.object_distance = side_truck_info.object_distance
        msg.object_distance_camera = 9999.0
        msg.object_distance_lidar = 9999.0

        if msg.has_object:
            info_msg = SafetyResObj()
            info_msg.confidence = side_truck_info.confidence
            info_msg.in_zone1 = side_truck_info.in_zone1
            info_msg.in_zone2 = side_truck_info.in_zone2
            info_msg.object_type = side_truck_info.object_type
            info_msg.position_x = side_truck_info.position_x
            info_msg.position_y = side_truck_info.position_y
            msg.object_list = [info_msg]

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = "gantry_side_truck_detect_frame"
        msg.header = msg_header

        # 发布消息
        self.gantry_side_truck_det_publisher.publish(msg)
        self.logger.info(
            f"\nPublish detect message \
                \narea: {msg.area_code} \
                \ndevice: {msg.cam_code_list} \
                \ndistance: {msg.object_distance} \
                \nhas_object: {msg.has_object} \
                \nhas_person: {msg.has_person} \
                \nzone1: {side_truck_info.in_zone1} \
                \nzone2: {side_truck_info.in_zone2}"
        )

    def _request_save_image(self, frame_id:FixedFrameId, device_id: int, area_code: int, is_enter_data: bool=False):
        extra = {
            "task": "save_data",
            "device_id": device_id,
            "area_code": area_code,
            "is_enter_data": is_enter_data,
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
        is_concurrency = True if self.is_request_save_image else False
        self.image_cli.request_image(frame_id=result.frame_id, cam_id=result.device_id, need_rectify=True, is_concurrency=is_concurrency,**extra)
    
    def _save_detect_data(self, current_time: float, img: np.ndarray, device_id:int, area_code:int, is_enter_data: bool=False, zone_name: str = "zone_side"):
        """
        保存进入和离开区域的数据
        """
        current_timestamp = int(current_time * 1000)
        self._save_collision_detect_data(
            img,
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
        self, img, device_id, area_code, enter_timestamp, is_enter_data=False, zone_name=None
    ):
        """
        保存检测到物体的图像和点云数据
        新的目录结构: /data/rtg_pic/DATE/algl_gantry_collision_detect_package/ZONE/DEVICEID
        Args:
            img: 处理后的图像（相机数据，可能为None）
            device_id: 设备ID
            area_code: 区域代码
            enter_timestamp: 进入事件的时间戳（进入图和离开图都使用这个时间戳）
            is_enter_data: 是否为进入数据（True=进入图，False=离开图）
            zone_name: 区域名称（固定zone_side）
        Returns:
            saved_files: 保存的文件路径列表
            timestamp: 时间戳
        """
        try:
            from datetime import datetime

            # 获取当前日期作为目录名
            current_date = datetime.now().strftime("%Y-%m-%d")

            # 创建保存目录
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
    logger = node.get_logger("gantry_side_truck_detect_node")

    gantry_side_truck_detect_node = GantrySideTruckDetectNode()
    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
        executor = CustomMultiThreadedExecutor()
        executor.add_node(gantry_side_truck_detect_node)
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
            gantry_side_truck_detect_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()