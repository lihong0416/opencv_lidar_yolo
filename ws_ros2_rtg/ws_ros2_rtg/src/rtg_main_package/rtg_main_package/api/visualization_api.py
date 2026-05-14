from rtg_common_package.data_objects.api_msg import ApiMsg, GuideMission, EndGuideMission, QueryGuideStatus, TaskInfo
from rtg_common_package.data_objects.enums.api_enum import ApiMsgNameEnum
from rtg_common_package.event import (
    Rtg_event_bus,
    SafetyDetectionResultUpdateEvent,
    RtgExceptionUpdateEvent,
    SafetyAlarmStatusUpdateEvent,
)
from rtg_dao_package.entity import ApiConfig
from rtg_common_package.base.zmq_api_base import ZmqApiNodeBaseWithHeartbeat
from rtg_common_package.service.api_msg_service import ZmqTask
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from ..service.vi.truck_guide_service import TruckGuideService
from ..service.vi.truck_detect_service import TruckDetectService
from ..service.vi.container_detect_service import ContainerDetectService
from ..service.vi.safety_process_service import SafetyProcessService
from ..ros2.visualization_api_node import VisualizationApiNode
from rtg_common_package.data_objects.api_msg import SpreaderPositionStatus, ContainerRecognizeResult, SafetyAlarmStatus
from loguru._logger import Logger as _Logger
from rtg_algorithm_interfaces.msg import TaskInfoMsg, ResetScanRes
from rtg_common_package.loggers.logger_utils import create_global_logger
from ..utils.vi.common_util import is_not_at_spreader_container_detect_area


class VisualizationApi(ZmqApiNodeBaseWithHeartbeat):
    def __init__(self, api_config: ApiConfig, ros_node: VisualizationApiNode):
        super().__init__(api_config, ros_node)
        self.node: VisualizationApiNode = ros_node
        self.MC_receiver: str = api_config.default_receiver

        self.logger: _Logger = create_global_logger(
            log_format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level:<8}</level> | {name}:{function}:{line} - <level>{message}</level>",
            log_sink=f"./node_logs/{self.node.get_name()}/{self.node.get_name()}.log",
            log_rotation="1 day",
            log_retention="30 days",
            log_level="INFO",
        )

        # 每100ms周期性发送VI004
        self.vi004timer = self.node.create_timer(0.1, self.renew_VI004, MutuallyExclusiveCallbackGroup())
        self.vi013timer = self.node.create_timer(0.1, self.renew_VI013, MutuallyExclusiveCallbackGroup())
        self.vi007timer = self.node.create_timer(0.1, self.renew_VI007, MutuallyExclusiveCallbackGroup())
        self.vi008timer = self.node.create_timer(0.1, self.renew_VI008, MutuallyExclusiveCallbackGroup())
        self.vi002timer = self.node.create_timer(0.1, self.renew_VI002, MutuallyExclusiveCallbackGroup())
        self.vi001timer = self.node.create_timer(0.1, self.renew_VI001, MutuallyExclusiveCallbackGroup())
        self.vi012timer = self.node.create_timer(0.5, self.renew_VI012, MutuallyExclusiveCallbackGroup())
        self.vi015timer = self.node.create_timer(0.1, self.renew_VI015, MutuallyExclusiveCallbackGroup())

        Rtg_event_bus.register(SafetyDetectionResultUpdateEvent, self.safety_result_update_event)
        Rtg_event_bus.register(RtgExceptionUpdateEvent, self.on_rtg_exception_event)
        Rtg_event_bus.register(SafetyAlarmStatusUpdateEvent, self.safety_alarm_event)

        self.guide_service = TruckGuideService(ros_node)
        self.container_detect_service = ContainerDetectService(ros_node)
        self.truck_detect_service = TruckDetectService(ros_node, self.container_detect_service)
        self.safety_process_service = SafetyProcessService(self.logger, ros_node)

    @ZmqTask(name=ApiMsgNameEnum.MC301)
    def _start_guide_task(self, msg: ApiMsg[GuideMission]) -> None:
        if msg.data is None:
            self.logger.warning(f"recv MC301 none, {msg}")
            return

        self.guide_service.start_task(msg.data)
        self.logger.info("start guide task")

    @ZmqTask(name=ApiMsgNameEnum.MC302)
    def _stop_guide_task(self, msg: ApiMsg[EndGuideMission]) -> None:
        if msg.data is None:
            self.logger.warning(f"recv MC302 none, {msg}")
            return
        if msg.data.lane_id is not None:
            lane_id = msg.data.lane_id
        else:
            lane_id = "00"
        self.guide_service.stop_task(lane_id)
        self.logger.info("stop guide task")

    @ZmqTask(name=ApiMsgNameEnum.MC303)
    def _query_guide_status(self, msg: ApiMsg[QueryGuideStatus]):
        if msg.data is None:
            self.logger.warning(f"recv MC303 none, {msg}")
            return

        status = self.guide_service.query_status(msg.data.lane_id)
        vi007_msg = self.create_send_msg(ApiMsgNameEnum.VI007, self.MC_receiver, [status])
        self.send_msg(vi007_msg)

    @ZmqTask(name=ApiMsgNameEnum.MC310)
    def _recv_task_info(self, msg: ApiMsg[TaskInfo]):
        if msg.data is None:
            self.logger.warning(f"recv MC310 none, {msg}")
            return 
        self.logger.info(f"recv task info = {msg}")
        _task_id = msg.data.task_id
        _truck_id = msg.data.truck_id
        _container_id = msg.data.container_id
        ros_msg = TaskInfoMsg(
            task_id = _task_id if _task_id is not None else "",
            truck_id = _truck_id if _truck_id is not None else "",
            container_id = _container_id if _container_id is not None else "",
        )
        self.node._task_info_publisher.publish(ros_msg)

    @ZmqTask(name=ApiMsgNameEnum.MC311)
    def _reset_stack_scan_result(self, msg: ApiMsg[None]):
        self.logger.info("recv MC311, reset stack scan result")
        # TODO 清理逻辑实现
        ros_msg = ResetScanRes(state=1)
        self.node._reset_scan_res_publisher.publish(ros_msg)

    def renew_VI007(self):
        try:
            if self.guide_service.has_task():
                self.guide_service.empty_sent_after_stop = False
            else:
                if self.guide_service.empty_sent_after_stop:
                    return
                self.guide_service.empty_sent_after_stop = True

            status = self.guide_service.query_status()
            vi007_msg = self.create_send_msg(ApiMsgNameEnum.VI007, self.MC_receiver, [status])
            self.send_msg(vi007_msg)
        except Exception as e:
            self.logger.exception(f"renewvi007 exception: {e}")

    def renew_VI002(self):
        try:
            if not self.node.need_renew_truck_detect:
                return
            self.node.need_renew_truck_detect = False

            truck_recognize_result = self.truck_detect_service.query_truck_recognize_result()

            vi002_msg = self.create_send_msg(ApiMsgNameEnum.VI002, self.MC_receiver, truck_recognize_result)
            self.send_msg(vi002_msg)
            self.logger.debug(f"send msg VI002 {vi002_msg}")
        except Exception as e:
            self.logger.exception(f"renewvi002 exception: {e}")

    def renew_VI001(self):
        """
        吊具上集装箱识别结果
        """
        try:
            spreader_has_container = False
            plc_info = self.node.plc_info
            if plc_info is not None and plc_info.spreader_lock:
                spreader_has_container = True

            if not spreader_has_container:
                vi001_msg = self.create_send_msg(
                    ApiMsgNameEnum.VI001, self.MC_receiver, [ContainerRecognizeResult.Create_empty()]
                )
                self.send_msg(vi001_msg)
            else:
                if is_not_at_spreader_container_detect_area(plc_info):
                    return

                result = self.container_detect_service.query_recognize_result()
                vi001_msg = self.create_send_msg(ApiMsgNameEnum.VI001, self.MC_receiver, [result])
                self.send_msg(vi001_msg)
            #self.logger.info(vi001_msg)
        except Exception as e:
            self.logger.exception(f"renewvi001 exception: {e}")

    def renew_VI004(self):
        try:
            spreader_cntr_height = self.node.spreader_cntr_height
            spreader_pos_info = self.node.spreader_pos_msg
            
            if spreader_pos_info is None and spreader_cntr_height is None:
                return
            
            container_height_val = 0.0
            if spreader_cntr_height is not None:
                container_height_val = spreader_cntr_height.container_height
            
            if spreader_pos_info is not None:
                vi004_msg = self.create_send_msg(
                    ApiMsgNameEnum.VI004,
                    self.MC_receiver,
                    data=SpreaderPositionStatus(
                        has_spreader=spreader_pos_info.has_spreader,
                        spreader_x=spreader_pos_info.spreader_x,
                        spreader_y=spreader_pos_info.spreader_y,
                        spreader_z=spreader_pos_info.spreader_z,
                        spreader_theta=spreader_pos_info.spreader_theta,
                        spreader_zeta=spreader_pos_info.spreader_zeta,
                        spreader_roll=spreader_pos_info.spreader_roll,
                        spreader_pitch=spreader_pos_info.spreader_pitch,
                        is_on_position=self.node.trolley_on_position,
                        current_row_index=self.node.current_row_index,
                        container_height=container_height_val
                    ),
                )
                self.send_msg(vi004_msg, True)
        except Exception as e:
            self.logger.exception(f"renew_VI004 failed: {e}")

    def renew_VI008(self):
        try:
            if not self.node.need_renew_truck_detect:
                return

            truck_container_pos = self.truck_detect_service.query_truck_container_pos()
            if truck_container_pos is None:
                return

            vi008_msg = self.create_send_msg(ApiMsgNameEnum.VI008, self.MC_receiver, truck_container_pos)
            self.send_msg(vi008_msg)
            self.truck_detect_service.publish_truck_land_pos_msg()
        except Exception as e:
            self.logger.exception(f"renewvi008 exception: {e}")

    def renew_VI012(self):
        try:
            if self.node.bay_scan_result is not None:
                vi012_msg = self.create_send_msg(ApiMsgNameEnum.VI012, self.MC_receiver, self.node.bay_scan_result)
                self.send_msg(vi012_msg)
        except Exception as e:
            self.logger.exception(f"renewvi012 exception: {e}")

    def renew_VI013(self):
        try:
            if self.node.gantry_pos_info is not None:
                vi013_msg = self.create_send_msg(ApiMsgNameEnum.VI013, self.MC_receiver, self.node.gantry_pos_info)
                self.send_msg(vi013_msg)
        except Exception as e:
            self.logger.exception(f"renewvi013 exception: {e}")

    def renew_VI015(self):
        try:
            if self.node.plc_info is None:
                return

            safe_status = self.safety_process_service.query_safety_status()
            vi015_msg = self.create_send_msg(ApiMsgNameEnum.VI015, self.MC_receiver, safe_status)
            self.send_msg(vi015_msg, True)
            # self.logger.debug(str(vi015_msg.data.key_camera_disconnect+vi015_msg.data.key_lidar_disconnect))
        except Exception as e:
            self.logger.exception(f"renewvi015 exception: {e}")

    def on_rtg_exception_event(self, event: RtgExceptionUpdateEvent):
        """
        处理RTG异常事件 - 更新异常状态并上报VI003
        """
        try:
            vi_except = event.data
            self.safety_process_service.update_exception_status(vi_except)
            vi003_msg = self.create_send_msg(ApiMsgNameEnum.VI003, self.MC_receiver, data=vi_except)
            self.send_msg(vi003_msg, True)
            self.logger.info(vi003_msg)
            self.logger.warning(f"VI003异常上报: {vi_except.exception_code} - {vi_except.detail}")

            # 只有影响VI015安全状态的异常才立即更新VI015
            if vi_except.exception_code in ["E101", "E201", "E202", "E203", "E209", "E210"]:
                self.logger.info(f"异常{vi_except.exception_code}影响VI015安全状态，立即更新VI015")
                self.renew_VI015()

        except Exception as vi_except:
            self.logger.error(f"处理RTG异常事件失败: {vi_except}")

    def safety_alarm_event(self, event: SafetyAlarmStatus):
        self.renew_VI015()

    def safety_result_update_event(self, event: SafetyDetectionResultUpdateEvent):
        """
        收取到感知结果后上报
        """
        self.renew_VI015()
