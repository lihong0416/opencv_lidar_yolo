from dataclasses import dataclass
import time
from algorithms_package.configs.algl_config_base import AlglStackLandDetectConfig
from gitlab import Any
from rtg_common_package import plc_utils
from rtg_common_package.data_objects.enums.model_enum import ModelEnum
from algl_stack_land_detect_package.services.debug_service import DebugService, DebugImageData
from sensor_device_interfaces.msg._plc_msg import PlcMsg
import rclpy
from rtg_algorithm_interfaces.msg import StackLandDetMsg, ExecStatusMsg
from rclpy.publisher import Publisher
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
import cv2
from std_msgs.msg import Header
from rclpy.qos import qos_profile_sensor_data
import os
from algorithms_package.algl_utils.ImageProcess import ImageProcess
import traceback
import copy
import numpy as np
from datetime import datetime
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from algl_stack_land_detect_package.utils.pos_fitter import RectFitter
from algl_stack_land_detect_package.services.camera_service import CameraService
from rtg_common_package.base.unified_inference_client_base import UnifiedInferenceClientBase
from rtg_dao_package.entity import ModelConfig
from action_msgs.srv import CancelGoal

from rtg_common_package.action_util import OnnxDetectionResult
from rtg_common_package.ros_server_client import FixedImageRequestContext
from rtg_common_package.action_util import ActionUtil


@dataclass
class LandDetectResult:
    status: int = 0  # 0 无效、 1 有效
    img: Any= None
    up_corner: tuple = ()
    down_corner: tuple = ()
    lock_corner: tuple = ()
    line_corner: tuple = ()


class StackLandDetectNode(UnifiedInferenceClientBase[AlglStackLandDetectConfig]):
    def __init__(self):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(7))

        self.device_name_map = {item.id: item.name for item in self.enabled_device_list}

        qos_profile_sensor_data.depth = 1
        self.stack_land_detect_publisher: Publisher = self.create_publisher(
            msg_type=StackLandDetMsg,
            topic="/algl/StackLandDetMsg",
            qos_profile=qos_profile_sensor_data
        )

        self.action_timer = self.create_timer(
            timer_period_sec=0.05, 
            callback=self._action_timer_callback,
            callback_group = MutuallyExclusiveCallbackGroup()
        )

        self.timer_group = MutuallyExclusiveCallbackGroup()
        self.timer = self.create_timer(
            timer_period_sec=0.04,
            callback=self._timer_callback,
            callback_group=self.timer_group
        )

        self.debug_service = DebugService(self.device_name_map, self.ALGL_CONFIG, self.logger)
        self.image_process = ImageProcess()
        self.camera_service = CameraService(self.device_name_map, self.ALGL_CONFIG, self.logger)

        self.laser_info = -1
        self.plc_info = None
        self.pre_spreader_landed = None

        self.land_save = False
        self.save_cnt = 0  # 着箱保存的计数器

        self.request_union_time: float = 0.0       # 请求的统一时间戳
        self.request_img_devices: set[int] = set() # 请求的图像设备列表，避免重复请求和漏请求
        self.request_try_cnt = 0                   # 请求图像的尝试次数，避免过度请求（一次检测回调触发一次请求图片）
        self.max_request_try_cnt = 3               # 最大尝试次数，超过后重置请求状态

        self.is_detecting = False
        self.res_dict: dict[int, LandDetectResult] = {
            15: LandDetectResult(),
            16: LandDetectResult(),
            17: LandDetectResult(),
            18: LandDetectResult()
        }

        self.crop_area_dict = {
            15: [560, 0, 1360, 960],  # x1, y1, x2, y2
            16: [550, 0, 1350, 920],
            17: [580, 160, 1380, 1080],
            18: [540, 150, 1340, 1080]
        }
        
        self.task_type = None # pick / land / kpts / None
        self.task_state = None
        self.task_object_height:float = 2.6
        self.task_running_time = None

        self.vision_land_fault: int = 0
        self._init_exec_status_subscriber()

        self.reset_res_msg_count = 10
        self.reset_res_msg_max_count = 10
        self.send_empty_msg()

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
        self.logger.info(f"recv ExecStatusMsg {str(msg)}")
        if (msg.state == "running") and (msg.move_step in ["landing", "picking", "hoist_lowering"]):
            self.task_state = "running"
            self.reset_res_msg_count = self.reset_res_msg_max_count
            self.task_running_time = time.time()
        else:
            # 此发送空消息
            self.task_state = None
            if self.task_running_time is not None:
                elapsed_time = time.time() - self.task_running_time
                if elapsed_time > 3.0:  # 任务结束后超过3秒才发送空消息
                    self.send_empty_msg()    
            else:
                self.send_empty_msg()
        
        if msg.action_type == 1:
            self.task_type = None 
        elif msg.action_type == 2: # 抓箱
            self.task_type = "pick" 
        elif msg.action_type == 3: # 放箱
            if (msg.tier_no is None) or  (msg.tier_no == "None"): 
                self.task_type = None
            elif msg.tier_no == '1':
                self.task_type = "land"
            else:
                self.task_type = "kpts" 
        # else:
        #     self.task_type = None 
        self.task_object_height = msg.object_height

    def _feed_action_feedback(self, result_dict: dict[int, OnnxDetectionResult], model_config: ModelConfig) -> None:
        start_time = time.time()

        # is_detecting更新为False后，不再处理检测结果防止异步回调导致结果的错乱
        if not self.is_detecting:
            return
        
        model = ModelEnum(model_config.name)
        match model:
            case ModelEnum.CNTR_CORNER_KPTS:
                self._action_kpts_callback(list(result_dict.values()))
            case ModelEnum.CNTR_LOCKS_DET:
                self._action_pick_callback(list(result_dict.values()))
            case ModelEnum.BOX_LINE_DET:
                self._action_land_callback(list(result_dict.values()))
            case _:
                self.logger.warning(f"_feed_action_feedback with unknown model: {model}")

        end_time = time.time()
        # self.logger.warning(f"【{model.name}】抓放箱回调处理耗时: {(end_time - start_time)*1000:.3f} ms")

    def _on_image_response(self, img: np.ndarray, ctx: FixedImageRequestContext, **kwargs) -> None:
        try:
            frame_id = ActionUtil.extract_frame_id(ctx.frame_id)
            detect_result: LandDetectResult | None = kwargs.get("detect_result", None)
            model: ModelEnum | None = kwargs.get("model", None)
            device_id = kwargs.get("device_id", 0)
            union_time = kwargs.get("union_time", 0.0)
            bboxes = kwargs.get("bboxes", [])
            if detect_result is not None and model is not None:
                debug_image_data = DebugImageData(
                    device_id=device_id,
                    img=img,
                    model=model,
                    union_time=union_time,
                    bboxes=bboxes,
                    up_corner=detect_result.up_corner,
                    down_corner=detect_result.down_corner,
                    lock_corner=detect_result.lock_corner,
                    line_corner=detect_result.line_corner
                )
                self.debug_service.append_image(debug_image_data)          
        except Exception as e:
            self.logger.error(f"图片回调处理异常， {traceback.format_exc()}")
            
    def _action_save_image(self, model: ModelEnum, results: list[OnnxDetectionResult]):
        # 根据触发信号判断是否调用异步取图服务，并将结果传入回调函数以保存图片和调试信息
        if self.ALGL_CONFIG.DEBUG and self.save_cnt > 2:
            if self.request_union_time == 0.0:
                self.request_union_time = time.time()
            
            for result in results:
                if result.device_id in self.request_img_devices:
                    continue  # 已请求过该设备的图像，避免重复请求

                extra = {
                    "model": model,
                    "detect_result": copy.deepcopy(self.res_dict.get(result.device_id, None)),
                    "device_id": result.device_id,
                    "union_time": self.request_union_time,
                    "bboxes": result.bboxes
                }
                
                self.image_cli.request_image(frame_id=result.frame_id, cam_id=result.device_id, need_rectify=True, **extra)
                self.request_img_devices.add(result.device_id)
            
            self.request_try_cnt += 1
            if len(self.request_img_devices) == len(self.res_dict.keys()) or self.request_try_cnt >= self.max_request_try_cnt:
                self.request_union_time = 0.0
                # 重置请求列表，准备下一轮请求
                self.request_img_devices.clear()
                # 重置存图计数
                self.land_save, self.save_cnt = False, 0
                self.request_try_cnt = 0

    def _action_pick_callback(self, results: list[OnnxDetectionResult]):
        for result in results:
            lock_corner = self.camera_service.pick_box_process(result)
            if self.res_dict.get(result.device_id) is not None:
                self.res_dict[result.device_id].status = 1
                self.res_dict[result.device_id].lock_corner = lock_corner
            
                if len(lock_corner) > 0:
                    sed_time = result.stamp_ns / 1e9
                    device_name = self.camera_service.get_device_name(result.device_id)
                    self.logger.info(f"【{ModelEnum.CNTR_LOCKS_DET.name}】detect result, device={device_name}, lock={lock_corner}, 最终耗时: {(time.time() - sed_time)*1000:.3f} ms")

        if len(results) > 0:
            self._action_save_image(ModelEnum.CNTR_LOCKS_DET, results)

    def _action_land_callback(self, results: list[OnnxDetectionResult]):
        for result in results:
            line_corner = self.camera_service.land_box_process_v1(result)
            if self.res_dict.get(result.device_id) is not None:
                self.res_dict[result.device_id].status = 1
                self.res_dict[result.device_id].line_corner = line_corner

                if len(line_corner) > 0:
                    sed_time = result.stamp_ns / 1e9
                    device_name = self.camera_service.get_device_name(result.device_id)
                    self.logger.info(f"【{ModelEnum.BOX_LINE_DET.name}】detect result, device={device_name}, line={line_corner}, 最终耗时: {(time.time() - sed_time)*1000:.3f} ms")

        if len(results) > 0:
            self._action_save_image(ModelEnum.BOX_LINE_DET, results)

    def _action_kpts_callback(self, results: list[OnnxDetectionResult]):
        for result in results:
            crop_area = self.crop_area_dict.get(result.device_id)
            if crop_area is None:
                continue

            crop_x1 = crop_area[0]
            crop_y1 = crop_area[1]
            line_corner, lock_corner, up_corner, down_corner = self.camera_service.kpts_process_crop(result, crop_x1, crop_y1)

            if self.res_dict.get(result.device_id) is not None:
                self.res_dict[result.device_id].status = 1
                self.res_dict[result.device_id].line_corner = line_corner
                self.res_dict[result.device_id].lock_corner = lock_corner
                self.res_dict[result.device_id].up_corner = up_corner
                self.res_dict[result.device_id].down_corner = down_corner

                if (len(up_corner) > 0 or len(down_corner) > 0):
                    sed_time = result.stamp_ns / 1e9
                    device_name = self.camera_service.get_device_name(result.device_id)
                    self.logger.info(f"【{ModelEnum.CNTR_CORNER_KPTS.name}】detect result, device={device_name}, up_corner={up_corner}, down_corner={down_corner}, line={line_corner}, lock={lock_corner}, 最终耗时: {(time.time() - sed_time)*1000:.3f} ms")

        if len(results) > 0:
            self._action_save_image(ModelEnum.CNTR_CORNER_KPTS, results)

    def _plc_callback(self, msg: PlcMsg):
        self.plc_info = plc_utils.ros_to_zmq(msg)
        # 单点激光已弃用
        self.laser_info = -1  # 未检测        

        # 检测结果复位
        if self.plc_info.spreader_landed == False:
            self.vision_land_fault = 0

        # 检测状态复位
        if self.task_state != "running" or msg.hoist_height > 20.0 and msg.spreader_unlock:
            self.task_type = None

        # 发生着箱动作时视觉叠偏检测
        if self.pre_spreader_landed == False and self.plc_info.spreader_landed == True:
            self.land_save, self.save_cnt = True, 0
            self._check_land_fault()
        if self.land_save and self.plc_info.spreader_landed:
            self.save_cnt += 1
        else:  # 无着箱信号后的
            self.land_save = False

        self.pre_spreader_landed = copy.deepcopy(self.plc_info.spreader_landed)  

    def _cancel_all_actions(self):
        """取消所有"""
        self.is_detecting = False

        for action in self.action_dict.values():
            action.cancel_action()

    def _check_land_fault(self, ):     
        if self.plc_info is None:
            self.logger.warning("_check_land_fault with none plc info")
            return 
        
        if self.res_dict[15].status == 0 \
                or self.res_dict[16].status == 0 \
                or self.res_dict[17].status == 0 \
                or self.res_dict[18].status == 0:
            self.logger.warning("_check_land_fault with none res_dict")
            return  # 未更新识别结果时
        
        rect_fitter = RectFitter(spreader_20_flag=self.plc_info.spreader_20f, 
                        spreader_40_flag=self.plc_info.spreader_40f, 
                        output_height=self.task_object_height)
        match self.task_type:
            case "land":
                x, y, theta = rect_fitter.fit(
                    lu = self.res_dict[18].line_corner, 
                    ld = self.res_dict[15].line_corner,
                    ru = self.res_dict[17].line_corner, 
                    rd = self.res_dict[16].line_corner, 
                )
                left_yratio, right_yratio = rect_fitter.cal_line_ratio(
                    lu = self.res_dict[18].line_corner, 
                    ld = self.res_dict[15].line_corner,
                    ru = self.res_dict[17].line_corner, 
                    rd = self.res_dict[16].line_corner, 
                )
                self.logger.info(f"land position[land], x={x}, y={y}, theta={theta}, left_yratio={left_yratio}, right_yratio={right_yratio}")
                if (abs(x) > 0.035) or (abs(y) > 0.035) or abs(theta) > 0.009 or (not(0.5<left_yratio<2.0)) or (not(0.5<right_yratio<2.0)):
                    self.vision_land_fault = 1
                    self.logger.error(f"set vision_land_fault={self.vision_land_fault}")
            case "kpts":
                x, y, theta = rect_fitter.fit(
                    lu = self.res_dict[18].lock_corner, 
                    ld = self.res_dict[15].lock_corner,
                    ru = self.res_dict[17].lock_corner, 
                    rd = self.res_dict[16].lock_corner, 
                )
                self.logger.info(f"land position[kpts], x={x}, y={y}, theta={theta}")
                if (abs(x) > 0.035) or (abs(y) > 0.025) or abs(theta) > 0.05:
                    self.vision_land_fault = 2
                    self.logger.error(f"set vision_land_fault={self.vision_land_fault}")
            case _:
                # TODO 一些非任务模式下的补全
                if self.plc_info.hoist_height < 3.0 and self.plc_info.trolley_pos > 2.5 and self.plc_info.spreader_lock:
                    x, y, theta = rect_fitter.fit(
                        lu = self.res_dict[18].line_corner, 
                        ld = self.res_dict[15].line_corner,
                        ru = self.res_dict[17].line_corner, 
                        rd = self.res_dict[16].line_corner, 
                    )
                    left_yratio, right_yratio = rect_fitter.cal_line_ratio(
                        lu = self.res_dict[18].line_corner, 
                        ld = self.res_dict[15].line_corner,
                        ru = self.res_dict[17].line_corner, 
                        rd = self.res_dict[16].line_corner, 
                    )
                    self.logger.info(f"land position[land no task], x={x}, y={y}, theta={theta}, left_yratio={left_yratio}, right_yratio={right_yratio}")
                    if (abs(x) > 0.035) or (abs(y) > 0.025) or abs(theta) > 0.05 or (not(0.5<left_yratio<2.0)) or (not(0.5<right_yratio<2.0)):
                        self.vision_land_fault = 1
                        self.logger.error(f"set vision_land_fault={self.vision_land_fault}")
                elif self.plc_info.hoist_height > 3.0 and self.plc_info.trolley_pos > 2.5 and self.plc_info.spreader_lock:
                    x, y, theta = rect_fitter.fit(
                        lu = self.res_dict[18].lock_corner, 
                        ld = self.res_dict[15].lock_corner,
                        ru = self.res_dict[17].lock_corner, 
                        rd = self.res_dict[16].lock_corner, 
                    )
                    self.logger.info(f"land position[kpts no task], x={x}, y={y}, theta={theta}")
                    if (abs(x) > 0.035) or (abs(y) > 0.025) or abs(theta) > 0.05:
                        self.vision_land_fault = 2
                        self.logger.error(f"set vision_land_fault={self.vision_land_fault}")

    def _action_timer_callback(self):
        try:
            match self.task_type:
                case "pick":
                    if not self.is_detecting and not self.action_dict[ModelEnum.CNTR_LOCKS_DET].is_active:
                        self.action_dict[ModelEnum.CNTR_LOCKS_DET].request_action()
                        self.is_detecting = True
                case "land":
                    if not self.is_detecting and not self.action_dict[ModelEnum.BOX_LINE_DET].is_active:
                        self.action_dict[ModelEnum.BOX_LINE_DET].request_action()
                        self.is_detecting = True
                case "kpts":
                    if not self.is_detecting and not self.action_dict[ModelEnum.CNTR_CORNER_KPTS].is_active:
                        self.action_dict[ModelEnum.CNTR_CORNER_KPTS].request_action(self.crop_area_dict)
                        self.is_detecting = True
                case _:
                    if self.is_detecting:
                        self._cancel_all_actions()
        except Exception as e:
            self.logger.error(f"Failed in action timer callback: {traceback.format_exc()}")

    def _timer_callback(self):
        try:
            if self.res_dict[15].status == 0 \
                    or self.res_dict[16].status == 0 \
                    or self.res_dict[17].status == 0 \
                    or self.res_dict[18].status == 0:
                return  # 未更新识别结果时
            
            msg = StackLandDetMsg()
            msg.corner_ld = self.res_dict[15].lock_corner
            msg.corner_lu = self.res_dict[18].lock_corner
            msg.corner_rd = self.res_dict[16].lock_corner
            msg.corner_ru = self.res_dict[17].lock_corner

            if (len(self.res_dict[15].lock_corner) > 0) or (len(self.res_dict[16].lock_corner) > 0) \
                    or (len(self.res_dict[18].lock_corner) > 0) or (len(self.res_dict[17].lock_corner) > 0):
                msg.has_corner = True

            msg.line_ld = self.res_dict[15].line_corner
            msg.line_lu = self.res_dict[18].line_corner
            msg.line_rd = self.res_dict[16].line_corner
            msg.line_ru = self.res_dict[17].line_corner

            if (len(self.res_dict[15].line_corner) > 0) or (len(self.res_dict[16].line_corner) > 0) \
                    or (len(self.res_dict[18].line_corner) > 0) or (len(self.res_dict[17].line_corner) > 0):
                msg.has_line = True

            msg.laser_info = self.laser_info # 已废弃
            msg.vision_land_fault = self.vision_land_fault
            msg_header = Header()
            msg_header.stamp = self.get_clock().now().to_msg()
            msg_header.frame_id = f"stack_land_detect_frame"
            msg.header = msg_header

            if msg.has_corner or msg.has_line or msg.vision_land_fault > 0:
                self.logger.warning(f"stack land detect v2, msg {str(msg)}")
            self.stack_land_detect_publisher.publish(msg)
        except:
            self.logger.warning("save land res failed, {}".format(traceback.format_exc()))
        
    def send_empty_msg(self, ignore_counter=False):
        if self.reset_res_msg_count > 0 or ignore_counter:
            msg = StackLandDetMsg()
            msg.corner_ld = []
            msg.corner_lu = []
            msg.corner_rd = []
            msg.corner_ru = []
            msg.has_corner = False

            msg.line_ld = []
            msg.line_lu = []
            msg.line_rd = []
            msg.line_ru = []
            msg.has_line = False

            msg.laser_info = self.laser_info
            msg.vision_land_fault = self.vision_land_fault
            msg_header = Header()
            msg_header.stamp = self.get_clock().now().to_msg()
            msg_header.frame_id = f"stack_land_detect_frame"
            msg.header = msg_header

            self.stack_land_detect_publisher.publish(msg)
            self.clear_results()
            self.reset_res_msg_count -= 1

    def clear_results(self):
        self.res_dict = {
            15: LandDetectResult(),
            16: LandDetectResult(),
            17: LandDetectResult(),
            18: LandDetectResult()
        }

def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("algl_stack_land_detect_node")

    stack_land_detect_node = StackLandDetectNode()

    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
        executor = CustomMultiThreadedExecutor()
        executor.add_node(stack_land_detect_node)
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"stack_land_detect_node启动失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 确保节点销毁时上报异常
        try:
            stack_land_detect_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()