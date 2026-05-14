import time
import traceback
from algorithms_package.configs.algl_config_base import AlglPersonDetectConfig
from algl_person_detect_package.services.debug_service import DebugService, DebugImageData
from algl_person_detect_package.services.camera_spreader_service import CameraSpreaderService
from algl_person_detect_package.services.person_service_base import CameraPersonResult
from algorithms_package.algl_utils.ImageProcess import ImageProcess
import cv2
from algl_person_detect_package.data_base_v2 import RequestSpreaderImageData, RequestSaveImageData, RequestSaveAreaData, RequestDebugImageData
import rclpy
from rtg_algorithm_interfaces.msg import FixedFrameId, SafetyDetectMsg, SafetyResObj, ImageData
from rclpy.publisher import Publisher
import open3d as o3d
from std_msgs.msg import Header
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
import numpy as np
from typing import Any, Optional
from rclpy.qos import qos_profile_sensor_data
import copy

from rtg_common_package.base.unified_inference_client_base import UnifiedInferenceClientBase
from rtg_dao_package.entity import ModelConfig
from action_msgs.srv import CancelGoal
from sensor_device_interfaces.msg._plc_msg import PlcMsg

from rtg_common_package.action_util import OnnxDetectionResult
from rtg_common_package.ros_server_client import FixedImageRequestContext
from rtg_common_package.action_util import ActionUtil
from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from rtg_algorithm_interfaces.action import StreamAction
from rtg_common_package.ros_action_client import FailedReasonEnum, CancelReasonEnum
import threading

class PersonDetectSpreaderNode(UnifiedInferenceClientBase[AlglPersonDetectConfig]):
    def __init__(self):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        device_list = self.alg_dao.get_by_id(11)
        super().__init__(device_list)

        self.device_name_map = {item.id: item.name for item in self.enabled_device_list}

        self.debug_root_dir = "./debug_img_save/person_detect_spreader_v2"
        self.debug_service = DebugService(self.ALGL_CONFIG, self.debug_root_dir, self.device_name_map, self.logger)
        self.image_process = ImageProcess()

        self.person_service = CameraSpreaderService(self.ALGL_CONFIG, self.logger)
        self.hoist_height: float = 20.0  # 默认20米，实际会根据PLC消息更新

        # 用户缓存每个区域最后一次检测到人员的设备名称列表，用于消息上报
        self.latest_area_detect_devices_map: dict[int, list] = {}
        # 用于缓存每个区域的首次检测到人的图片，用于消息持续上报
        self.first_area_enter_img_map: dict[int, list] = {}  # area_code -> list of (timestamp, img_path)

        self.final_area_results: dict[int, dict[int, CameraPersonResult]] | None = None
        self.area_has_person_last_time = {}
        self.no_person_threshold = 3.0  # 多久没有检测到人员后，认为无人（秒）（离开检测区）
        self.reset_message_count = {}  # 记录每个设备复位消息的连续发送计数
        self.reset_message_count_threshold = 10  # 连续发送复位消息的最大次数，超过后即使无人也不再发送复位消息（离开检测区）
        self.update_area_no_person_and_send_time_lock = threading.Lock() #更新area_no_person_and_send_time锁
        self.area_no_person_and_send_time = {
            5:{
                'has_person': False,
                'lastest_time': 0.0,
            },
            6:{
                'has_person': False,
                'lastest_time': 0.0,
            },
            7:{
                'has_person': False,
                'lastest_time': 0.0,
            },
            8:{
                'has_person': False,
                'lastest_time': 0.0,
            }
        } #每个区域人员检测基本情况

        self.person_detect_publisher: Publisher = self.create_publisher(
            msg_type=SafetyDetectMsg,
            topic="/algl/SafetyDetectMsg",
            qos_profile=qos_profile_sensor_data,
        )

        self._start()

    def _start(self):
        self.send_reset_message(10)
        self.send_no_person_message_timer = self.create_timer(1, self.send_no_person_message)

        # 仅供调试时持续开启
        # self.action_dict[ModelEnum.PERSON_HIGHVIEW].request_action()

    def _plc_callback(self, msg: PlcMsg):
        try:
            if msg is None:
                return
            
            self.hoist_height = msg.hoist_height

            if msg.trolley_pos > 3.0 and msg.hoist_height < 16.0:
                if not self.action_dict[ModelEnum.PERSON_HIGHVIEW].is_active:
                    self.action_dict[ModelEnum.PERSON_HIGHVIEW].request_action()
            else:
                if self.action_dict[ModelEnum.PERSON_HIGHVIEW].is_active:
                    self.person_service.clear_cache()
                    self.send_reset_message(5)
                
                self.action_dict[ModelEnum.PERSON_HIGHVIEW].cancel_action()

        except Exception as e:
            self.logger.error(f"Failed to Process PLC Message: {traceback.format_exc()}")

    def _feed_action_feedback(self, detect_result_dict: dict[int, OnnxDetectionResult], model_config: ModelConfig):
        model = ModelEnum(model_config.name)
        match model:
            case ModelEnum.PERSON_HIGHVIEW:
                self._action_detect_callback(model, list(detect_result_dict.values()))
            case _:
                self.logger.warning(f"_feed_action_feedback with unknown model: {model}")

    def _on_action_done(self, result: StreamAction.Result, model_config: ModelConfig) -> None:
        self.person_service.clear_cache()

    def _on_action_cancel(self, response: CancelGoal.Response, cancel_reason: CancelReasonEnum, model_config: ModelConfig) -> None:
        self.person_service.clear_cache()

    def _on_action_fail(self, error_msg: str, failed_reason: FailedReasonEnum, model_config: ModelConfig) -> None:
        self.person_service.clear_cache()
    
    def _on_image_response(self, img: np.ndarray, ctx: FixedImageRequestContext, **kwargs: Any):
        try:
            frame_id = ActionUtil.extract_frame_id(ctx.frame_id)
            hoist_height: float = kwargs.get("hoist_height", 0)
            save_data: RequestSaveImageData | None = kwargs.get("save_data", None)
            debug_data: RequestDebugImageData | None = kwargs.get("debug_data", None)

            if img.size == 0:
                self.logger.warning(f"img size is 0")
                return

            if save_data is not None:     
                img_path = save_data.img_path
                detect_area = save_data.detect_area
                area_result = save_data.area_result

                if img_path is not None and len(img_path) > 0:      
                    self.logger.info(f"start save image，path: {img_path}")
                    img_tmp = np.ascontiguousarray(img.copy())
                    for res in area_result:
                        device_id = res.device_id
                        area_code = res.area_code
                        bboxes = res.bboxes
                        
                        if len(img_path) > 0:
                            # 绘制检测区域和人员框
                            if detect_area is not None and area_code in detect_area:
                                area_detect_area = detect_area[area_code]
                                if area_detect_area is not None and len(area_detect_area) > 0:
                                    cv2.polylines(img_tmp, [area_detect_area], True, (0, 255, 0), 3)

                            for bbox in bboxes:
                                x1, y1, x2, y2 = bbox
                                cv2.rectangle(img_tmp, (x1, y1), (x2, y2), (0, 0, 255), 5)
                    cv2.imwrite(img_path, img_tmp)
                    self.logger.info(f"end save image，path: {img_path}")

            if debug_data is not None:
                self.debug_service.append_image(DebugImageData(
                    device_id=str(debug_data.device_id),
                    img=img,
                    track_ids=debug_data.track_ids,
                    class_names=debug_data.class_names,
                    scores=debug_data.scores,
                    bboxes=debug_data.bboxes,
                    has_persons=debug_data.has_persons,
                    move_distances=debug_data.move_distances,
                    detect_area=debug_data.detect_area,
                    detect_area_result=debug_data.detect_area_result
                ))
        except Exception as e:
            self.logger.debug(f"Failed to Process Image Response: {traceback.format_exc()}")

    def _action_detect_callback(self, model:ModelEnum,  results: list[OnnxDetectionResult]):
        try: 
            hoist_height = self.hoist_height
            for result in results:
                self.person_service.camera_process(result, {"hoist_height": hoist_height})

            final_area_results: dict[int, dict[int, CameraPersonResult]] | None = self.person_service.get_compact_area_result()
            if final_area_results is not None:
                save_device_data: dict[int, RequestSpreaderImageData] = {}

                for area_code, area_result in final_area_results.items():
                    has_person = False
                    if any(res.has_person for res in area_result.values()):
                        has_person = True
                        self.reset_message_count[area_code] = self.reset_message_count_threshold
                        img_path_list = []
                        if area_code not in self.area_has_person_last_time:
                            # 首次检测到有人存图
                            img_path_list = self._update_save_image(save_device_data, area_code, area_result, suffix="", hoist_height=hoist_height)
                            self.first_area_enter_img_map[area_code] = img_path_list
                            self.logger.warning(f"Area {area_code} first detected person, saving image and sending message.")
                        
                        self.area_has_person_last_time[area_code] = time.time()
                        self.latest_area_detect_devices_map[area_code] = [self._get_device_name(res.device_id) for res in area_result.values() if res.has_person]
                        # self.latest_area_detect_devices_map[area_code] = [str(res.device_id) for res in area_result.values() if res.has_person]

                        with self.update_area_no_person_and_send_time_lock:
                            if area_code in self.area_no_person_and_send_time:
                                self.area_no_person_and_send_time[area_code]['lastest_time'] = time.time()
                                self.area_no_person_and_send_time[area_code]['has_person'] = True

                        self.send_detect_message(
                            area_code=area_code,
                            confidence=max(res.confidence for res in area_result.values() if res.has_person),
                            cam_code_lst=self.latest_area_detect_devices_map.get(area_code, []),
                            has_person=True,
                            save_image_list=self.first_area_enter_img_map.get(area_code, [])
                        )
                    else:
                        has_person = self._check_no_person_for(area_code, self.no_person_threshold)
                        if has_person:
                            with self.update_area_no_person_and_send_time_lock:
                                if area_code in self.area_no_person_and_send_time:
                                    self.area_no_person_and_send_time[area_code]['lastest_time'] = time.time()
                                    self.area_no_person_and_send_time[area_code]['has_person'] = True
                            self.send_detect_message(
                            area_code=area_code,
                            confidence=0.0,
                            cam_code_lst=self.latest_area_detect_devices_map.get(area_code, []),
                            has_person=True,
                            save_image_list=self.first_area_enter_img_map.get(area_code, [])
                        )
                        else:
                            if self.reset_message_count.get(area_code, 0) > 0:
                                # 从有人员变为无人，存图（离开的图片不用上传给主控）
                                if self.reset_message_count[area_code] == self.reset_message_count_threshold:
                                    self._update_save_image(save_device_data, area_code, area_result, suffix="leave", hoist_height=hoist_height)
                                    self.logger.warning(f"Area {area_code} detected person leave, saving image and sending message.")
                                self.reset_message_count[area_code] -= 1

                                with self.update_area_no_person_and_send_time_lock:
                                    if area_code in self.area_no_person_and_send_time:
                                        self.area_no_person_and_send_time[area_code]['lastest_time'] = time.time()
                                        self.area_no_person_and_send_time[area_code]['has_person'] = False

                                self.send_detect_message(
                                    area_code=area_code,
                                    confidence=0.0,
                                    cam_code_lst=[],
                                    has_person=False,
                                    save_image_list=[]
                                )

                            self.first_area_enter_img_map[area_code] = []
                            self.latest_area_detect_devices_map[area_code] = []       

                if self.ALGL_CONFIG.DEBUG:
                    self._update_debug_image(save_device_data, results, final_area_results, hoist_height)

                # 触发图片请求（包含调试图和存图），并在回调中处理图片保存和消息发送等后续流程
                self._request_image(save_device_data)
                
                self._final_result_log(final_area_results, result.stamp_ns)
             
            # 刷新最终结果
            self.final_area_results = final_area_results
                            
        except Exception as e:
            self.logger.error(f"Failed to Process Gantry Person Action Callback: {traceback.format_exc()}")
            return

    def send_no_person_message(self):
        with self.update_area_no_person_and_send_time_lock:
            for area_code in self.area_no_person_and_send_time.keys():
                has_person = self.area_no_person_and_send_time[area_code].get('has_person', False)
                lastest_time = self.area_no_person_and_send_time[area_code].get('lastest_time', 0.0)
                if has_person == True:
                    continue
            
                current_time = time.time()
                if (current_time - lastest_time) > 2:
                    self.area_no_person_and_send_time[area_code]['lastest_time'] = current_time
                    self.logger.info(f"area_code:{area_code} send no person message")
                    self.send_detect_message(
                        area_code=area_code,
                        confidence=0.0,
                        cam_code_lst=[],
                        has_person=False,
                        save_image_list=[]
                    )

    def send_reset_message(self, try_count: int = 5):
        """发送复位消息，连续发送多条确保接收到"""
        for i in range(0, try_count):
            for area_code in [6]:
                self.send_detect_message(
                    area_code=area_code,
                    confidence=0.0,
                    cam_code_lst=[],
                    has_person=False,
                    save_image_list=[]
                )
                time.sleep(0.02)  # 20ms间隔
    
    def send_detect_message(
        self,
        area_code,
        confidence,
        cam_code_lst,
        has_person: bool,
        save_image_list: list,
    ):
        """发送检测结果消息"""
        # 构建消息
        msg = SafetyDetectMsg()
        msg.area_code = area_code
        msg.cam_code_list = cam_code_lst
        msg.has_object = has_person  # 只要有人员即为有物体
        msg.has_person = has_person
        msg.object_distance = 9999.0
        msg.object_distance_camera = 9999.0
        msg.object_distance_lidar = 9999.0

        if msg.has_person:
            info_msg = SafetyResObj()
            info_msg.confidence = confidence
            info_msg.in_zone1 = False
            info_msg.in_zone2 = False
            info_msg.object_type = "person"
            info_msg.position_x = 0.0
            info_msg.position_y = 0.0
            msg.object_list = [info_msg]

        # 添加图像数据
        msg.images = []
        for img_info in save_image_list:
            img_data = ImageData()
            img_data.image = img_info["image"]
            img_data.datetime = img_info["datetime"]
            msg.images.append(img_data)

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = "person_detect_gantry_frame"
        msg.header = msg_header

        # 发布消息
        self.person_detect_publisher.publish(msg)

    def _check_no_person_for(self, area_code: int, duration:float = 3.0) -> bool:
        # 清理状态（延迟3秒，防止粘滞机制）
        has_person = False
        current_time = time.time()
        if area_code in self.area_has_person_last_time:
            has_person = True
            if current_time - self.area_has_person_last_time[area_code] >= duration:
                has_person = False
                del self.area_has_person_last_time[area_code]
        else:
            has_person = False
        
        return has_person

    def _get_device_name(self, device_id: int) -> str:
        return self.device_name_map.get(device_id, f"Unknown({device_id})")

    def _update_save_image(self, save_device_data: dict[int, RequestSpreaderImageData], area_code: int, area_result: dict[int, CameraPersonResult],  suffix: str = "", hoist_height: float =0.0):
        img_path_list: list = []
        for res in area_result.values():
            # 有后缀说明是离开，不用判断是否有人
            if len(suffix) == 0 and not res.has_person:
                continue

            if res.device_id not in save_device_data:
                save_device_data[res.device_id] = RequestSpreaderImageData(
                    frame_id=res.frame_id,
                    hoist_height=hoist_height,
                    save_data=None,
                    debug_data=None
                )
            
            if save_device_data[res.device_id].save_data is None:
                detect_area = self.person_service.get_detect_area(res.device_id, {"hoist_height": hoist_height})
                
                img_path, relative_img_pth = self.image_process.generate_img_filename("algl_person_detect_package", str(res.device_id),  suffix)
                save_device_data[res.device_id].save_data = RequestSaveImageData(
                    img_path=img_path,
                    datetime=int(res.stamp_ns / 1e6),
                    detect_area=detect_area,
                    area_result=[]
                )
            
                img_path_list.append({
                    "image": relative_img_pth,
                    "datetime": int(res.stamp_ns / 1e6)
                })
            
            if save_device_data[res.device_id].save_data is not None:
                save_device_data[res.device_id].save_data.area_result.append(RequestSaveAreaData( # type: ignore
                    device_id=res.device_id,
                    area_code=area_code,
                    bboxes=res.bboxes
                ))
        return img_path_list
    
    def _update_debug_image(self, save_device_data: dict[int, RequestSpreaderImageData], results: list[OnnxDetectionResult], area_results: dict[int, dict[int, CameraPersonResult]], hoist_height: float):
        device_ids: set[int] = set()
        for area_result in area_results.values():
            device_ids.update(area_result.keys())

        for device_id in device_ids:
            detect_area = self.person_service.get_detect_area(device_id, {"hoist_height": hoist_height})
            detect_area_result: dict[int, bool] = {}
            best_track_map: dict[int, dict[str, Any]] = {}
            has_person_in_any_area = False
            frame_id = None

            for area_code, area_result in area_results.items():
                device_result = area_result.get(device_id, None)
                if device_result is None:
                    detect_area_result[area_code] = False
                    continue

                detect_area_result[area_code] = device_result.has_person
                if device_result.has_person:
                    has_person_in_any_area = True

                if frame_id is None:
                    frame_id = device_result.frame_id

                for track_id, class_name, score, bbox, has_person, move_distance in zip(
                    device_result.track_ids,
                    device_result.class_names,
                    device_result.scores,
                    device_result.bboxes,
                    device_result.has_persons,
                    device_result.move_distances,
                ):
                    existing = best_track_map.get(track_id, None)
                    if existing is None:
                        best_track_map[track_id] = {
                            "track_id": track_id,
                            "class_name": class_name,
                            "score": score,
                            "bbox": bbox,
                            "has_person": has_person,
                            "move_distance": move_distance,
                        }
                        continue

                    if has_person and not existing["has_person"]:
                        best_track_map[track_id] = {
                            "track_id": track_id,
                            "class_name": class_name,
                            "score": score,
                            "bbox": bbox,
                            "has_person": has_person,
                            "move_distance": move_distance,
                        }

            if not has_person_in_any_area or frame_id is None:
                continue

            track_ids = [item["track_id"] for item in best_track_map.values()]
            class_names = [item["class_name"] for item in best_track_map.values()]
            scores = [item["score"] for item in best_track_map.values()]
            bboxes = [item["bbox"] for item in best_track_map.values()]
            has_persons = [item["has_person"] for item in best_track_map.values()]
            move_distances = [item["move_distance"] for item in best_track_map.values()]

            if device_id not in save_device_data:
                save_device_data[device_id] = RequestSpreaderImageData(
                    frame_id=frame_id,
                    hoist_height=hoist_height,
                    save_data=None,
                    debug_data=None
                )

            save_device_data[device_id].debug_data = RequestDebugImageData(
                device_id=device_id,
                track_ids=track_ids,
                class_names=class_names,
                scores=scores,
                bboxes=bboxes,
                has_persons=has_persons,
                move_distances=move_distances,
                detect_area=copy.deepcopy(detect_area),
                detect_area_result=detect_area_result
            )

    def _request_image(self, save_device_data: dict[int, RequestSpreaderImageData]):
        if not save_device_data:
            return
        
        for device_id, data in save_device_data.items():
            frame_id: FixedFrameId | None = data.frame_id

            if frame_id is None:
                self.logger.warning(f"the frame_id pointer is invalid.")
                continue

            frame_str = ActionUtil.extract_frame_id(frame_id)
            if frame_str is None or len(frame_str) == 0:
                self.logger.warning(f"the len of frame_id is 0")
                continue
            
            extra = {
                "hoist_height": data.hoist_height,
                "save_data":  data.save_data,
                "debug_data": data.debug_data,
            }
            
            # 有存图需求时开启并发请求，防止被过滤
            is_concurrency = False if data.save_data is None else True
            self.image_cli.request_image(frame_id=frame_id, cam_id=device_id, need_rectify=False, is_concurrency=is_concurrency, **extra)
    
    def _final_result_log(self, final_area_results: dict[int, dict[int, CameraPersonResult]], frame_stamp_ns: int):
        if any(res.has_person for area_result in final_area_results.values() for res in area_result.values()):
            frame_stamp = frame_stamp_ns / 1e9
            self.logger.warning("final result, area: {}, processing_time: {:.3f} ms".format(
                {area_code: [self._get_device_name(res.device_id) for res in area_result.values() if res.has_person] for area_code, area_result in final_area_results.items()},
                (time.time() - frame_stamp) * 1000
            ))

def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    rclpy.init(args=args)
    logger = node.get_logger("spreader_side_truck_detect_node")

    person_detect_spreader_node = PersonDetectSpreaderNode()
    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
        executor = CustomMultiThreadedExecutor()
        executor.add_node(person_detect_spreader_node)
        executor.spin()
    except KeyboardInterrupt:
        logger.warning("Caught KeyboardInterrupt, shutting down person_detect_spreader_node...")
    except ExternalShutdownException:
        logger.warning("外部请求节点关闭，person_detect_spreader_node 正常退出")
    except Exception as e:
        logger.error(f"person_detect_spreader_node启动失败: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁时上报异常
        try:
            person_detect_spreader_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()