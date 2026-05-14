from threading import Lock
import time
import traceback
from typing import Optional

# from rtg_common_package.base.rtg_service_base import RtgServiceBase
from rtg_common_package.data_objects.api_msg import (
    ActionStatus,
    ApiMsg,
    AutoAlignment,
    ControlModuleStatus,
    CurrentAction,
    ForceGuide,
    ModeSwitchRequest,
    MonitorConfirm,
    PlcRtgStatus,
    RtgAction,
    StopRtg,
    WorkArea,
    WorkMode,
    WorkPosition,
    GantryPositionData,
    RtgCtException
)
from rtg_common_package.data_objects.enums.api_enum import ApiMsgNameEnum
from rtg_common_package.data_objects.enums.rtg_enum import (
    ActionModeEnum,
    ActionTypeEnum,
    PositionTypeEnum,
    RtgActionStatusEnum,
    RtgMoveStepEnum,
    WorkStateEnum,
    LandingType
)
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
from rtg_common_package.data_objects.enums.rtg_enum import (
    SpreaderSizeEnum,
)
from rtg_common_package.custom_exception import RtgWorkFlowException, RtgWorkFlowStop
from rtg_common_package.event import SpreaderPositionUpdateEvent
from rtg_dao_package.entity import ApiConfig
from rtg_common_package.base.zmq_api_base import ZmqApiNodeBaseWithHeartbeat
from rtg_common_package.service.api_msg_service import ZmqTask

from ..service.work_flow_context import WorkFlowStatusEnum
from ..service.rtg_service import RtgService
from ..service.control_utils import find_nearest_pos
from ..service.work_flow_service import (
    RtgWorkFlow,
    RtgWorkFlowContext,
)
from ..ros2.controller_api_node import ControllerApiNode
from rtg_common_package.event import (PlcUpdateEvent, RtgFeedBackEvent, GantryPositionUpdateEvent, 
                                      Rtg_event_bus, StackLandPositionUpdateEvent, TruckLandPositionUpdateEvent,
                                      RepeatLandFeedbackEvent)
from loguru import logger
from loguru._logger import Logger as _Logger

from rtg_algorithm_interfaces.msg import ExecStatusMsg, BayScanMsg, GantryVisionTriggerMsg

from std_msgs.msg import Header
from rtg_common_package.loggers.logger_utils import create_global_logger, bind_global_logger
from rtg_main_package.utils.task_record_helper import task_time_record, move_step_record

class ZmqMsgContext:
    pass

class ControllerApi(ZmqApiNodeBaseWithHeartbeat):
    def __init__(self, api_config: ApiConfig, ros_node: ControllerApiNode):
        super().__init__(api_config, ros_node)
        self.node: ControllerApiNode = ros_node
        self.MC_receiver: str = api_config.default_receiver
        self.work_flow: RtgWorkFlow = RtgWorkFlow(self.node)
        self.ctx: RtgWorkFlowContext = self.work_flow.context
        self.rtg_service: RtgService = RtgService(self.ctx, self.node)

        self.work_state: WorkStateEnum = (
            WorkStateEnum.DEBUG if api_config.debug else WorkStateEnum.NORMAL
        )
        self.action_lock: Lock = Lock()
        self.logger: _Logger = bind_global_logger(log_rotation='00:00', module = "ControllerApi", colorize=False, 
                                log_sink="/home/dnt/ws_ros2_rtg/node_logs/ControllerApi/ControllerApi.log",
                                log_format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level:<8}</level> | {function}:{line} - <cyan>{message}</cyan>", )
        self.node.create_timer(0.05, self.rtg_service.auto_steering_step)
        Rtg_event_bus.register(RtgFeedBackEvent, self.on_feedback_event)
        Rtg_event_bus.register(PlcUpdateEvent, self.on_plc_update_event)
        Rtg_event_bus.register(RepeatLandFeedbackEvent, self.on_repeat_land_feedback_event) 

    def on_feedback_event(self, event: RtgFeedBackEvent):
        msg = self.create_send_msg(
            msg_name=event.msg_type, receiver=self.MC_receiver, data=event.data
        )
        self.send_msg(msg)
        self.msg_cache.set_msg(msg)

    def on_plc_update_event(self, event: PlcUpdateEvent):
        """ plc消息更新后 """
        if self.node.ros_msg_ctx.plc_info_msg is None:
            self.logger.warning(f"ctx.plc_info is none")
            return
        # self.logger.info(f"time dec = {self.node.ros_msg_ctx.plc_info_msg.source_timestamp} - {int(time.time()*1000)}")
        # self.logger.info(f"trolley_velocity ref={self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb} - vel={self.node.ros_msg_ctx.plc_info_msg.trolley_velocity}")
        # self.logger.info(f"hoist_velocity ref={self.node.ros_msg_ctx.plc_info_msg.joystick_hoist_fb} - vel={self.node.ros_msg_ctx.plc_info_msg.hoist_velocity}")
        
        # 自动对位时，允许非自动模式下移动 
        if self.node.ros_msg_ctx.plc_info_msg.ctrl_mode_auto is not True and \
            self.ctx.stop_flag is not True and self.ctx.auto_steering_flag != True and\
            self.ctx.alignment_state != 1: # 对位状态 0=不在对位中 1=对位中 2=到位 3=失败
                self.ctx.stop_flag = True
                self.logger.warning("set stop while plc not in auto mode")
        
        if (
            self.node.ros_msg_ctx.plc_info_msg.ctrl_mode_manual and 
            self.node.ros_msg_ctx.plc_info_msg.ctrl_mode_remote and 
            self.node.ros_msg_ctx.plc_info_msg.gantry_move_assist
        ):
            if not self.ctx.auto_steering_flag:
                self.ctx.auto_steering_flag = True
                self.auto_steering_feedback()
        else:
            self.ctx.auto_steering_flag = False

    def action_feedback(
        self,
        state: RtgActionStatusEnum,
        err: Optional[str] = None,
        current_action: Optional[CurrentAction] = None
    ):
        if current_action:
            action = current_action
        else:
            action: Optional[CurrentAction] = self.ctx.current_action

        if action is None:
            return

        self.ctx.action_status = state
        data = ActionStatus(
            task_id=action.task_id,
            action_index=action.action_index,
            state=state.value,
            err_msg=err,
            move_step=(
                self.ctx.move_step.value
                if self.ctx.move_step is not None
                else None
            ),
            confirm_flag = self.ctx.confirm_flag
        )
        feedback_msg = self.create_send_msg(
            ApiMsgNameEnum.CT002, self.MC_receiver, data
        )
        # print(feedback_msg)
        self.send_msg(feedback_msg)
        self.msg_cache.set_ct_msg(feedback_msg)

        self.send_exec_status_msg(action, state, data.move_step)

    def on_repeat_land_feedback_event(
        self,
        event: RepeatLandFeedbackEvent,
    ):
        state = RtgActionStatusEnum.RUNNING
        action: Optional[CurrentAction] = self.ctx.current_action

        if action is None:
            return

        self.ctx.action_status = state
        data = ActionStatus(
            task_id=action.task_id,
            action_index=action.action_index,
            state=state.value,
            err_msg=None,
            move_step=(
                self.ctx.move_step.value
                if self.ctx.move_step is not None
                else None
            ),
            repeat_landing_times=event.data,
        )
        feedback_msg = self.create_send_msg(
            ApiMsgNameEnum.CT002, self.MC_receiver, data
        )
        # print(feedback_msg)
        self.send_msg(feedback_msg)
        self.msg_cache.set_ct_msg(feedback_msg)

    def auto_alignment_feedback(self, type, state):
        self.ctx.alignment_state = state
        current_action: Optional[CurrentAction] = self.ctx.current_action
        data: ControlModuleStatus = ControlModuleStatus.Create(
            work_state=self.work_state,
            work_mode=self.ctx.work_mode,
            work_area=self.ctx.work_area,
        )
        data.task_id = current_action.task_id if current_action is not None else None
        data.action_index = (
            current_action.action_index if current_action is not None else None
        )
        data.action_state = (
            self.ctx.action_status.value
            if self.ctx.action_status is not None
            else None
        )
        data.is_running_auto_alignment = True if state == 1 else False
        data.is_running_auto_steering = self.ctx.auto_steering_flag
        data.alignment_type = type
        data.alignment_state = state
        feedback_msg = self.create_send_msg(
            ApiMsgNameEnum.CT004, self.MC_receiver, data
        )
        self.send_msg(feedback_msg)
        self.msg_cache.set_ct_msg(feedback_msg)

    def auto_steering_feedback(self):
        current_action: Optional[CurrentAction] = self.ctx.current_action
        data: ControlModuleStatus = ControlModuleStatus.Create(
            work_state=self.work_state,
            work_mode=self.ctx.work_mode,
            work_area=self.ctx.work_area,
        )
        data.task_id = current_action.task_id if current_action is not None else None
        data.action_index = (
            current_action.action_index if current_action is not None else None
        )
        data.action_state = (
            self.ctx.action_status.value
            if self.ctx.action_status is not None
            else None
        )
        data.is_running_auto_steering = True
        wait_send_msg = self.create_send_msg(
            msg_name=ApiMsgNameEnum.CT004, receiver=self.default_receiver, data=data
        )
        self.send_msg(wait_send_msg)
        self.msg_cache.set_ct_msg(wait_send_msg)

    @ZmqTask(name=ApiMsgNameEnum.MC102)
    def stop_operate(self, msg: ApiMsg[StopRtg]):
        self.logger.info(f"receive {msg} ")
        if msg.data is None:
            return
        self.logger.info('got stop msg', msg)
        self.ctx.stop_mode = msg.data
        self.ctx.stop_flag = True

    @ZmqTask(name=ApiMsgNameEnum.MC104)
    def update_work_mode(self, msg: ApiMsg[WorkMode]):
        self.logger.info(f"receive {msg} ")
        if msg.data is None:
            return
        self.ctx.work_mode = msg.data

    @ZmqTask(name=ApiMsgNameEnum.MC105)
    def select_work_status(self, msg: ApiMsg[None]):
        """
        查询控制状态, 返回CT004
        """
        self.logger.info("MC105 start process")
        current_action: Optional[CurrentAction] = self.ctx.current_action
        data: ControlModuleStatus = ControlModuleStatus.Create(
            work_state=self.work_state,
            work_mode=self.ctx.work_mode,
            work_area=self.ctx.work_area,
        )
        data.task_id = current_action.task_id if current_action is not None else None
        data.action_index = (
            current_action.action_index if current_action is not None else None
        )
        data.action_state = (
            self.ctx.action_status.value
            if self.ctx.action_status is not None
            else None
        )
        # TODO 设置堆场号
        # data.block =
        response_msg: ApiMsg[ControlModuleStatus] = self.create_send_msg(
            msg_name=ApiMsgNameEnum.CT004, receiver=self.MC_receiver, data=data
        )
        self.send_msg(response_msg)

    @ZmqTask(name=ApiMsgNameEnum.MC113)
    def update_work_area(self, msg: ApiMsg[WorkArea]):
        # self.logger.info(f"receive {msg} ")
        if msg.data is None:
            return False

        self.ctx.work_area = msg.data
        return True
    
    @ZmqTask(name=ApiMsgNameEnum.MC114)
    def force_guide_position(self, msg: ApiMsg[ForceGuide]):
        self.logger.info(f"receive {msg} ")
        pass

    @ZmqTask(name=ApiMsgNameEnum.MC115)
    def update_monitor_confirm(self, msg: ApiMsg[MonitorConfirm]):
        self.logger.info(f"receive {msg} ")
        if msg.data is None:
            return
        self.ctx.monitor_confirm = msg.data

    @ZmqTask(name=ApiMsgNameEnum.MC116)
    def auto_alignment(self, msg: ApiMsg[AutoAlignment]):
        self.logger.info(f"receive {msg} ")
        # print(f'receive {msg}')
        if msg.data is None:
            return False
        if (self.ctx.status != WorkFlowStatusEnum.IDLE):
            self.action_feedback(RtgActionStatusEnum.REJECT)
            return
        # 自动对位状态但不在自动对位范围
        if (msg.data.auto_alignment == 1 and self.node.ros_msg_ctx.gantry_pos_msg.in_auto_alignment_range == False): # type: ignore
            self.action_feedback(RtgActionStatusEnum.REJECT)
            return
        self.ctx.stop_flag = False
        self.ctx.status = WorkFlowStatusEnum.RUNNING
        self.auto_alignment_feedback(type=msg.data.auto_alignment, state=1) # TODO: 反馈开始对位

        if msg.data.auto_alignment == 1:
            try:
                # TODO 堆场坐标维护方案待定
                bays = [
                    12.534, 13.296, 26.228, 35.931, 39.160, 42.389, 48.863, 52.092,
                    55.321, 61.795, 65.024, 68.253, 77.956, 90.888, 100.591, 103.820,
                    107.049, 113.523, 116.752, 119.981, 126.455, 129.684, 132.913, 142.616,
                    155.548, 165.251, 168.480, 171.709, 178.528, 184.986, 188.215, 191.444,
                    205.564, 218.496, 228.199, 231.428, 234.657, 241.131, 244.36, 247.589,
                    254.063, 257.292, 260.521, 266.995, 270.224, 273.453, 283.156, 296.088,
                    305.791, 309.02, 312.249, 318.723, 321.952, 325.181, 331.655, 334.884,
                    338.113, 347.816, 360.748
                ]
                
                target_gantry = find_nearest_pos(bays, self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos) # type: ignore
                self.logger.info(f"auto_alignment move to {target_gantry}, bay=Y1Y2")
                self.rtg_service.move_gantry(1.0, target_gantry)
                
                # 等待视觉定位结果，并进行微调
                time.sleep(3)  
                if self.node.ros_msg_ctx.gantry_pos_msg.vision_pos_state == 1:  # 可用
                    self.logger.info(f'视觉定位成功')
                    self.logger.info(f'rtk pos:{self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos}')
                    self.logger.info(f'vision offset:{self.node.ros_msg_ctx.gantry_pos_msg.vision_offset:.4f}')
                    if abs(self.node.ros_msg_ctx.gantry_pos_msg.vision_offset) > 0.01:
                        self.logger.info('开始视觉微调')
                        self.rtg_service.move_gantry_alignment(self.node.ros_msg_ctx.gantry_pos_msg.vision_offset)
                        self.logger.info('视觉微调完成')     
                        trigger_msg = GantryVisionTriggerMsg()
                        trigger_msg.header.stamp = self.node.get_clock().now().to_msg() 
                        trigger_msg.trigger_type = 3  
                        self.node.vision_trigger_publisher.publish(trigger_msg)                             
                elif self.node.ros_msg_ctx.gantry_pos_msg.vision_pos_state == 2:  # 不可用
                    self.logger.warning('视觉定位失败，跳过微调')
                
                self.auto_alignment_feedback(type=msg.data.auto_alignment, state=2) # TODO: 反馈对位成功
                self.logger.info('auto alignment succeeds')            
            except Exception as e:
                self.auto_alignment_feedback(type=msg.data.auto_alignment, state=3) # TODO: 反馈对位失败
                self.logger.warning('auto alignment failed')
                self.logger.warning(f"Exception {traceback.format_exc()}")
                raise RtgWorkFlowException(
                    "auto_alignment failed! "
                ) from e
            finally:
                self._clear()
        elif msg.data.auto_alignment == 2:
            # 从配置文件获取自动对位行位置
            try:
                rows = self.work_flow.context.alignment_row_pos
            except Exception as e:
                # 如果配置加载失败，使用默认的653配置
                self.logger.warning(f"Failed to load auto alignment config, using default. Error: {e}")
                rows = [0.350, 3.650, 6.310, 9.254, 12.080, 15.000, 17.760]
            target_trolley = find_nearest_pos(rows, self.node.ros_msg_ctx.plc_info_msg.trolley_pos)  # type: ignore
            target_trolley = target_trolley#+0.001*(900-0.5*(self.node.ros_msg_ctx.plc_info_msg.agss1+self.node.ros_msg_ctx.plc_info_msg.agss2)) # type: ignore
            try:
                self.rtg_service.move_trolley(1.0, target_trolley)
                # self.rtg_service.move_trolley_anti_swing(v_max=1.05, target=7.03)
                self.auto_alignment_feedback(type=msg.data.auto_alignment, state=2) 
                self.logger.info('auto alignment succeeds')
            except Exception as e:
                self.auto_alignment_feedback(type=msg.data.auto_alignment, state=3) 
                self.logger.warning('auto alignment failed')
                self.logger.warning(traceback.print_exc())
                raise RtgWorkFlowException(
                    "auto_alignment failed! "
                ) from e
            finally:
                self._clear()

    def send_exec_status_msg(self, action: CurrentAction, state: RtgActionStatusEnum, move_step: Optional[str]):
        msg: ExecStatusMsg = ExecStatusMsg()
        msg_header = Header()
        msg_header.stamp = self.node.get_clock().now().to_msg()
        msg_header.frame_id = f"exec_status_frame"

        msg.header = msg_header
        msg.task_id = action.task_id if action.task_id else "None"
        msg.action_index = action.action_index if action.action_index else 0
        msg.state = state.value if state.value else "None"
        msg.move_step = move_step if move_step else "None"
        msg.action_type = action.action_type if action.action_type else 1
        msg.action_mode = action.action_mode if action.action_mode else "None"
        msg.position_type = action.target_position.position_type if action.target_position.position_type else 3
        msg.row_no = action.target_position.row_no if action.target_position.row_no else "None"
        msg.block = action.target_position.block if action.target_position.block else "None"
        msg.tier_no = action.target_position.tier_no if action.target_position.tier_no else "None"
        msg.bay_no = action.target_position.bay_no  if action.target_position.bay_no else "None"
        msg.bay_size = action.target_position.bay_size if action.target_position.bay_size else 20
        msg.truck_pos = action.target_position.truck_pos if action.target_position.truck_pos else "None"
        msg.truck_type = action.truck_type if action.truck_type else "None"
        msg.hoist_height =  action.target_position.hoist_height if action.target_position.hoist_height else 0.0
        msg.trolley_pos = action.target_position.trolley_pos if action.target_position.trolley_pos else 0.0 
        msg.gantry_pos = action.target_position.gantry_pos if action.target_position.gantry_pos else 0.0
        msg.object_height = action.object_height if action.object_height else 0.0  # 添加箱高信息
        
        self.node.task_state_publisher.publish(msg)

    @ZmqTask(name=ApiMsgNameEnum.MC101)
    def exec_action(self, msg: ApiMsg[RtgAction]):
        self.logger.info(f"receive {msg} ")
        if msg.data is None or msg.data.currentAction is None:
            self.logger.info('empty')
            return
        
        self.ctx.next_action = msg.data.currentAction
        self.action_feedback(RtgActionStatusEnum.RECEIVED, 
                             current_action=msg.data.currentAction)
        if self.ctx.status != WorkFlowStatusEnum.IDLE:
            self.ctx.stop_flag = True
        
        with self.action_lock:
            if self.ctx.next_action:
                if (
                    self.ctx.next_action.task_id != msg.data.currentAction.task_id 
                    or self.ctx.next_action.action_index != msg.data.currentAction.action_index
                ):
                    self.action_feedback(
                        state=RtgActionStatusEnum.ABORT, 
                        err="当前任务不是最后一个任务", 
                        current_action=msg.data.currentAction
                    )
                    return
                else:
                    self.ctx.current_action = msg.data.currentAction
                    self.ctx.next_action = None

            if not self.ctx.current_action:
                self.logger.warning(f"当前没有可执行的动作")
                return
            
            current_action: CurrentAction = self.ctx.current_action
            self.ctx.status = WorkFlowStatusEnum.RUNNING
            self.action_feedback(RtgActionStatusEnum.RUNNING)
            
            self.ctx.stop_flag = False
            self.ctx.confirm_flag = False
            task_recorder = task_time_record()
            task_recorder.set_start(task_id=current_action.task_id, action_index=current_action.action_index, 
                                    action_type=current_action.action_type, target_row_no=current_action.target_position.row_no,
                                    target_tier_no=current_action.target_position.tier_no, start_time=time.time())
            self.logger.info(f"running {msg}")

            target_position: WorkPosition = current_action.target_position

            try:
                if self.node.ros_msg_ctx.plc_info_msg is None:
                    raise RtgWorkFlowStop("plc_info is None")

                # region 拉升吊具
                target_hoist = target_position.hoist_height
                try:
                    self._check_stop()
                    # 需要动大车或者动小车时才动起升
                    if (
                        abs(self.node.ros_msg_ctx.plc_info_msg.gantry_pos - target_position.gantry_pos)
                        > 0.2
                        or abs(
                            self.node.ros_msg_ctx.plc_info_msg.trolley_pos - target_position.trolley_pos
                        )
                        > 0.01
                    ):  
                        target_hoist = min(max(target_position.hoist_height, self.rtg_service.context.hoist_top_stop_height), self.rtg_service.context.hoist_top_stop_height) # 上停止位，652特定参数                    
                        if self.node.ros_msg_ctx.plc_info_msg.spreader_unlock and (current_action.action_type != ActionTypeEnum.PARK.value)\
                            and self.node.ros_msg_ctx.plc_info_msg.hoist_height < target_hoist-0.15: # 非park任务 + 空吊具 + 比作业任务高度高
                            target_hoist -= 0.3
                        # # if self.context.plc_info.hoist_height < target_hoist:
                        # if self.ctx.work_mode.spreader_move_mode == 1: # 小门框路径测试, 7.5m 默认高度
                        #     target_hoist = max(target_position.hoist_height, 7.5,
                        #                        current_action.truck_safety_height, current_action.stack_safety_height)
                        # else:
                        #     target_hoist = min(max(target_position.hoist_height, self.ctx.hoist_top_stop_height), self.ctx.hoist_top_stop_height) # 上停止位，652特定参数
                        
                        self.ctx.move_step = RtgMoveStepEnum.HOIST_LIFTING
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
            
                        # if current_action.action_type == ActionTypeEnum.LAND.value and self.node.ros_msg_ctx.plc_info_msg.spreader_landed==True:
                        #     self.logger.info(f"slow hoist lifting from {self.node.ros_msg_ctx.plc_info_msg.hoist_height} to {self.node.ros_msg_ctx.plc_info_msg.hoist_height+0.45}")
                        #     self.rtg_service.move_hoist(0.1, self.node.ros_msg_ctx.plc_info_msg.hoist_height + 0.45)
                        #     time.sleep(2)

                        self.logger.info(f"hoist lifting from {self.node.ros_msg_ctx.plc_info_msg.hoist_height} to {target_hoist}")
                        self.logger.info(f"now gantry_pos {self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos} target {target_position.gantry_pos}") # type: ignore
                        self.logger.info(f"now trolley_pos {self.node.ros_msg_ctx.plc_info_msg.trolley_pos} target {target_position.trolley_pos}\n")
                        self.logger.info(f"hoist moving to {target_hoist}")

                        step_recorder = move_step_record(tag="hoist move")
                        step_recorder.set_start_info(start_time=time.time(), start_pos=self.node.ros_msg_ctx.plc_info_msg.hoist_height, target_pos=target_hoist)
                        # self.rtg_service.move_hoist(1.0, target_hoist)
                        self.rtg_service.move_hoist_fast(target_hoist)
                        self.ctx.move_step = RtgMoveStepEnum.HOIST_ARRIVE
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
                        self.logger.info(f"end hoist move")
                        step_recorder.set_end_info(end_time=time.time(), end_pos=self.node.ros_msg_ctx.plc_info_msg.hoist_height)
                        task_recorder.move_step_record_list.append(step_recorder)
                        # time.sleep(3)
                        self.logger.info(f'error: {abs(target_hoist-self.node.ros_msg_ctx.plc_info_msg.hoist_height)}')
                    else:
                        self.logger.info(f"don't nedd to hoist lifting, now pos {self.node.ros_msg_ctx.plc_info_msg.hoist_height}, target pos {target_hoist}")
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e)
                    self.logger.warning(f"hoist move to {target_hoist} failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")   
                    raise RtgWorkFlowException(
                        f"hoist move to {target_hoist} failed"
                    ) from e                 
                except Exception as e:
                    self.logger.warning(f"hoist move to {target_hoist} failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                    raise RtgWorkFlowException(
                        f"hoist move to {target_hoist} failed"
                    ) from e

                # endregion

                # region 吊具回零
                try:
                    self._check_stop()
                    self.logger.info(f"embedded spreader home")
                    self.rtg_service.spreader_home()
                    # self.rtg_service.spreader_zero()
                    # self.rtg_service.spreader_zero_encoder()
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e)
                    self.logger.warning(f"spreader home failed, Exception: {traceback.format_exc()}")                
                except Exception as e:
                    self.logger.warning(f"spreader home failed, Exception:  {traceback.format_exc()}")
                    raise RtgWorkFlowException("spreader home error") from e
                # endregion

                # region 移动大车
                try:
                    self._check_stop()
                    if (
                        abs(self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos - target_position.gantry_pos) # type: ignore
                        > 0.2
                    ):
                        # 动大车前需要取车道上方
                        if abs(self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos - target_position.gantry_pos) > 1: # type: ignore
                            self.logger.info(f"trolley move from {self.node.ros_msg_ctx.plc_info_msg.trolley_pos} to 0.5")
                            step_recorder = move_step_record(tag="trolley move")
                            step_recorder.set_start_info(start_time=time.time(), start_pos=self.node.ros_msg_ctx.plc_info_msg.trolley_pos, target_pos=0.5)
                            self.ctx.move_step = RtgMoveStepEnum.TROLLEY_MOVING
                            self.action_feedback(state=RtgActionStatusEnum.RUNNING)
                            self.rtg_service.move_trolley(1.0, 0.5)
                            self.ctx.move_step = RtgMoveStepEnum.TROLLEY_ARRIVE
                            step_recorder.set_end_info(end_time=time.time(), end_pos=self.node.ros_msg_ctx.plc_info_msg.trolley_pos)
                            task_recorder.move_step_record_list.append(step_recorder)
                
                        # 大车移动距离>1m时才需要监控确认
                        if abs(self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos - target_position.gantry_pos) > 1 \
                            and current_action.action_mode == ActionModeEnum.SUPERVISE.value: # type: ignore
                            self._require_mc_confirm()

                        self.ctx.move_step = RtgMoveStepEnum.GANTRY_MOVING
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
                        self.logger.info(f"gantry move from {self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos} to {target_position.gantry_pos}") # type: ignore                       

                        # region 调整吊具尺寸
                        try:
                            self._check_stop()
                            self.logger.info(f"adjust spreadersize to {current_action.spreader_size}")
                            self.rtg_service.adjust_spreader(
                                size=SpreaderSizeEnum(current_action.spreader_size),
                                asyn = True
                            )
                        except Exception as e:
                            self.logger.warning(f"adjust spreadersize failed")
                            self.logger.warning(f"Exception {traceback.format_exc()}")
                            raise RtgWorkFlowException("adjust spreader failed") from e
                        # endregion

                        step_recorder = move_step_record(tag="trolley move")
                        step_recorder.set_start_info(start_time=time.time(), start_pos=self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos, target_pos=target_position.gantry_pos)
                        self.rtg_service.move_gantry(self.ctx.gantry_vel_max, target_position.gantry_pos)

                        # TODO 待确认正式流程
                        # # region RTK大车定位测试
                        # # time.sleep(5)
                        # s = target_position.gantry_pos - self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos
                        # self.logger.info(f'rtk pos error:{s:.4f}')
                        # if abs(s) > 0.01:
                        #     self.rtg_service.move_gantry_alignment(-s)
                        #     time.sleep(3)
                        #     self.logger.info(f'gantry correction: {self.node.ros_msg_ctx.plc_info_msg.gantry_pos:.4f}')
                        # endregion

                        # # 发送视觉检测触发消息
                        trigger_msg = GantryVisionTriggerMsg()
                        trigger_msg.header.stamp = self.node.get_clock().now().to_msg()
                        trigger_msg.trigger_type = 1  # 1=大车到位
                        self.node.vision_trigger_publisher.publish(trigger_msg)
                        # self.logger.info('发送视觉检测触发消息')
                        
                        # 等待视觉定位结果，并进行微调
                        time.sleep(5)  
                        if self.node.ros_msg_ctx.gantry_pos_msg.vision_pos_state == 1:  # 可用
                            self.logger.info(f'视觉定位成功')
                            self.logger.info(f'rtk pos:{self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos}')
                            self.logger.info(f'vision offset:{self.node.ros_msg_ctx.gantry_pos_msg.vision_offset:.4f}')
                            if abs(self.node.ros_msg_ctx.gantry_pos_msg.vision_offset) > 0.01:
                                self.logger.info('开始视觉微调')
                                self.rtg_service.move_gantry_alignment(self.node.ros_msg_ctx.gantry_pos_msg.vision_offset)
                                self.logger.info('视觉微调完成')     
                                trigger_msg = GantryVisionTriggerMsg()
                                trigger_msg.header.stamp = self.node.get_clock().now().to_msg() 
                                trigger_msg.trigger_type = 3  
                                self.node.vision_trigger_publisher.publish(trigger_msg)                             
                        elif self.node.ros_msg_ctx.gantry_pos_msg.vision_pos_state == 2:  # 不可用
                            self.logger.warning('视觉定位失败，跳过微调')


                        # 更新状态为到位并发送反馈
                        self.ctx.move_step = RtgMoveStepEnum.GANTRY_ARRIVE
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
                        step_recorder.set_end_info(end_time=time.time(), end_pos=self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos)
                        task_recorder.move_step_record_list.append(step_recorder)
                    else:
                        self.logger.info(f"don't need to gantry move, now pos {self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos:.2f}, target pos {target_position.gantry_pos:.2f}") # type: ignore
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e)
                    self.logger.warning(f"gantry move failed, Exception: {traceback.format_exc()}")                   
                except Exception as e:
                    self.logger.warning(f"gantry move failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                    raise RtgWorkFlowException(
                        f"gantry move to {target_position.gantry_pos} failed"
                    ) from e
                # endregion

                # region 移动小车
                try:
                    if current_action.action_type == ActionTypeEnum.PARK.value:
                        target_trolley = target_position.trolley_pos
                    else:
                        # target_trolley_list = self.ctx.standard_row_pos
                        target_trolley_list = self.ctx.last_row_pos
                        row_index = int(target_position.row_no)
                        target_trolley = target_trolley_list[row_index]+0.001*(900-0.5*(self.node.ros_msg_ctx.plc_info_msg.agss1+self.node.ros_msg_ctx.plc_info_msg.agss2))
                        # target_trolley -= 0.04
                    if current_action.action_type != ActionTypeEnum.PARK.value and \
                        self._auto_landing_type() == LandingType.STACK.value:
                        target_trolley -= 0.02
                        target_trolley = min(target_trolley, 17.90)
                    if current_action.action_type != ActionTypeEnum.PARK.value and \
                        target_position.position_type == PositionTypeEnum.CT.value:
                        target_trolley = self.node.ros_msg_ctx.truck_land_pos_msg.land_x
                    
                    self._check_stop()
                    if (
                        abs(self.node.ros_msg_ctx.plc_info_msg.trolley_pos - target_trolley)
                        > 0.01
                    ):
                        self.logger.info(f"trolley move from {self.node.ros_msg_ctx.plc_info_msg.trolley_pos} to {target_trolley}")
                        step_recorder = move_step_record(tag="trolley move")
                        step_recorder.set_start_info(start_time=time.time(), start_pos=self.node.ros_msg_ctx.plc_info_msg.trolley_pos, target_pos=target_trolley)
                        self.ctx.move_step = RtgMoveStepEnum.TROLLEY_MOVING
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
                        self.rtg_service.move_trolley(1.16, target_trolley)
                        # self.rtg_service.move_trolley_fast(target_trolley)
                        self.ctx.move_step = RtgMoveStepEnum.TROLLEY_ARRIVE
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
                        step_recorder.set_end_info(end_time=time.time(), end_pos=self.node.ros_msg_ctx.plc_info_msg.trolley_pos)
                        task_recorder.move_step_record_list.append(step_recorder)
                        # time.sleep(2)
                        self.logger.info(f"end trolley move, trolley pos error: {(target_trolley-self.node.ros_msg_ctx.plc_info_msg.trolley_pos):.3f}")
                    else:
                        print(f"don't need trolley move, now pos {self.node.ros_msg_ctx.plc_info_msg.trolley_pos}, target pos {target_trolley}")
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e)
                    self.logger.warning(f"trolley move failed, Exception: {traceback.format_exc()}")                
                except Exception as e:
                    self.logger.warning(f"trolley move failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                    raise RtgWorkFlowException(
                        f"trolley move to {target_position.trolley_pos} failed"
                    ) from e
                # endregion

                # region 检查吊具尺寸
                try:
                    self._check_stop()
                    self.logger.info(f"adjust spreadersize to {current_action.spreader_size}")
                    self.rtg_service.adjust_spreader(
                        size=SpreaderSizeEnum(current_action.spreader_size),
                        asyn=False
                    )
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e)
                    self.logger.warning(f"adjust spreadersize failed, Exception: {traceback.format_exc()}")
                
                except Exception as e:
                    self.logger.warning(f"adjust spreadersize failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                    raise RtgWorkFlowException("adjust spreader failed") from e
                # endregion

                # region 检查导板
                try:
                    if current_action.target_position.position_type == PositionTypeEnum.CT.value:
                        if current_action.target_position.truck_pos == 'front':
                            self.rtg_service.flipper_left(0)
                            self.rtg_service.flipper_right(1)
                        elif current_action.target_position.truck_pos == 'rear':
                            self.rtg_service.flipper_left(1)
                            self.rtg_service.flipper_right(0)
                        elif current_action.target_position.truck_pos == 'center':
                            self.rtg_service.flipper_left(1)
                            self.rtg_service.flipper_right(1)
                    if current_action.target_position.position_type == PositionTypeEnum.CY.value:
                        self.rtg_service.flipper_left(1)
                        self.rtg_service.flipper_right(1)
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e)
                    self.logger.warning(f"flipper unresponded, Exception: {traceback.format_exc()}")                   
                except Exception as e:
                    self.logger.warning(f"flipper unresponded")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                    raise RtgWorkFlowException(
                        "flipper unresponded"
                    ) from e
                # endregion

                # region 防打保龄检查
                try:
                    self._check_stop()
                    # if current_action.action_type>1 and target_position.position_type==1:
                    #     dis = self._get_safety_distance()
                    #     self.logger.info(f"distance to adjacent row is {dis}")
                    #     if dis < 2.8:
                    #         raise RtgWorkFlowException(f'too close to adjacent row, dis={dis}', err_code=ExceptionCodeEnum.E129.value)
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e)                
                except Exception as e:
                    self._require_mc_switch_action_mode(current_action)
                    self.action_feedback(state=RtgActionStatusEnum.FAIL)
                    self.logger.warning(f"too close to adjacent row")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                    raise RtgWorkFlowException("too close to adjacent row", err_code=ExceptionCodeEnum.E129.value) from e
                # endregion

                # region 下降至等待位
                target_hoist = None
                try:
                    self._check_stop()
                    if abs(self.node.ros_msg_ctx.plc_info_msg.hoist_height-target_position.hoist_height) > 0.05:
                        self.ctx.move_step = RtgMoveStepEnum.HOIST_LOWERING
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)

                        target_hoist = self._get_hoist_lower_height(
                            current_action, target_position
                        )
                        # self.logger.info(f"cal target hoist {target_hoist:.2f}/{current_action.truck_safety_height:.2f}, accoirding {current_action}")
                        
                        # # TODO 准确的小车高度
                        # if target_position.position_type > 1:
                        #     target_hoist = self.context.truck_land_pos.land_z + 2.0
                        # if target_hoist is None:
                        #     return
                        step_recorder = move_step_record(tag="hoist move")
                        step_recorder.set_start_info(start_time=time.time(), start_pos=self.node.ros_msg_ctx.plc_info_msg.hoist_height, target_pos=target_hoist)
                        
                        self.logger.info(f"hoist lowering from {self.node.ros_msg_ctx.plc_info_msg.hoist_height} to {target_hoist}")
                        if current_action.action_type != ActionTypeEnum.PARK.value:
                            if current_action.action_mode == ActionModeEnum.SUPERVISE.value:
                                self.logger.info('hoist move to supervise_wait_height')
                                target_height = current_action.supervise_wait_height
                                self.rtg_service.move_hoist(1.0, target_height)
                                self._require_mc_confirm()
                                self.logger.info(
                                    "hoist lower after confirm moving to {}".format(
                                        target_hoist
                                    )
                                )
                            elif (
                                current_action.action_mode == ActionModeEnum.SEMI_AUTO.value
                            ):
                                self.logger.info('hoist move to safety height')
                                safety_height = current_action.stack_safety_height if current_action.target_position.position_type == 1 else current_action.truck_safety_height
                                self.rtg_service.move_hoist(1.0, safety_height)                                
                                self._require_mc_switch_action_mode(current_action)
                                self.logger.info(
                                    "hoist lower moving to {} switch manual".format(
                                        target_hoist
                                    )
                                )
                                time.sleep(0.01) # 等待切换手动完成
                                self.action_feedback(state=RtgActionStatusEnum.COMPLETE)
                                return
                        else:
                            self.logger.info(f"hoist moving to {target_hoist}")
                        # self.rtg_service.move_hoist(1.0, target_hoist)

                        self.ctx.move_step = RtgMoveStepEnum.HOIST_LOWERING
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
                        
                        self.rtg_service.move_hoist_fast(target_hoist)
                        self.ctx.move_step = RtgMoveStepEnum.HOIST_ARRIVE
                        step_recorder.set_end_info(end_time=time.time(), end_pos=self.node.ros_msg_ctx.plc_info_msg.hoist_height)
                        task_recorder.move_step_record_list.append(step_recorder)
                        # time.sleep(3)
                        self.logger.info(f'end move_hoist, pos error: {abs(target_hoist-self.node.ros_msg_ctx.plc_info_msg.hoist_height)}')                    
                    else:
                        self.logger.info(f"don't need hoist lift, now pos {self.node.ros_msg_ctx.plc_info_msg.hoist_height}, target pos {target_position.hoist_height}")
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e)  
                    self.logger.warning(f"hoist lift failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")                      
                except Exception as e:
                    self.logger.warning(f"hoist lift failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                    traceback.print_exc()
                    raise RtgWorkFlowException(
                        f"hoist move to {target_hoist} failed"
                    ) from e
                # endregion

                # region 抓放
                try:
                    step_recorder = move_step_record(tag="land move")
                    step_recorder.set_start_info(start_time=time.time(), start_pos=0.0, target_pos=0.0)
                    if current_action.action_type == ActionTypeEnum.PICK.value:
                        self.logger.info(f"pick ctnr move to {target_position.hoist_height - 0.3:.2f}")
                        self._check_stop()
                        self.ctx.move_step = RtgMoveStepEnum.PICKING
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
                        self.rtg_service.pick_ctrl(target_position.hoist_height - 0.3)
                        self.ctx.move_step = RtgMoveStepEnum.PICK_COMPLETE
                    elif current_action.action_type == ActionTypeEnum.LAND.value:
                        self.logger.info(f"land ctnr move to {target_position.hoist_height - 0.3:.2f}")
                        self._check_stop()
                        self.ctx.move_step = RtgMoveStepEnum.LANDING
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
                        if target_position.position_type == 1:
                            if target_position.hoist_height > 3.0:
                                self.rtg_service.stack_ctrl(current_action.object_height, current_action.max_repeat_landing_times)
                            else:
                                self.rtg_service.ground_ctrl(current_action.object_height, current_action.max_repeat_landing_times)
                        elif target_position.position_type == 2:
                            self.rtg_service.load_ctrl(target_position.hoist_height - 0.3)
                        self.ctx.move_step = RtgMoveStepEnum.DROP_COMPLETE
                    step_recorder.set_end_info(end_time=time.time(), end_pos=0.0)
                    task_recorder.move_step_record_list.append(step_recorder)
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e) 
                    self.logger.warning(f"Stack task failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")                    
                except Exception as e:
                    self._require_mc_switch_action_mode(current_action)
                    self.action_feedback(state=RtgActionStatusEnum.FAIL)
                    self.logger.warning(f"Stack task failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                    raise RtgWorkFlowException("pick/land ctrl failed") from e
                # endregion

                # region 吊具移动到结束位置(抓放任务)
                try:
                    if current_action.action_type != ActionTypeEnum.PARK.value:
                        self.ctx.move_step = RtgMoveStepEnum.HOIST_LIFTING
                        self._check_stop()
                        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
                        target_hoist = self._get_hoist_lift_height(
                            current_action, target_position
                        )
                        if self.node.ros_msg_ctx.plc_info_msg.spreader_unlock and (current_action.action_type != ActionTypeEnum.PARK.value): # 非park任务 + 空吊具
                            target_hoist -= 0.3 # 抓放任务

                        self.logger.info(f"end hoist lifting from {self.node.ros_msg_ctx.plc_info_msg.hoist_height} to {target_hoist}")
                        step_recorder = move_step_record(tag="hoist move")
                        step_recorder.set_start_info(start_time=time.time(), start_pos=self.node.ros_msg_ctx.plc_info_msg.hoist_height, target_pos=target_hoist)
                        # self.rtg_service.move_hoist(1.0, target_hoist)
                        self.rtg_service.move_hoist_fast(target_hoist)
                        step_recorder.set_end_info(end_time=time.time(), end_pos=self.node.ros_msg_ctx.plc_info_msg.hoist_height)
                        task_recorder.move_step_record_list.append(step_recorder)
                        # time.sleep(2)
                        self.logger.info(f'end hoist lift , pos error: {abs(target_hoist-self.node.ros_msg_ctx.plc_info_msg.hoist_height)}')                    
                        self.ctx.move_step = RtgMoveStepEnum.HOIST_ARRIVE
                        self.action_feedback(state=RtgActionStatusEnum.COMPLETE)
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e) 
                    self.logger.warning(f"hoist lifting failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                except Exception as e:
                    self.logger.warning(f"hoist lifting failed")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                    raise RtgWorkFlowException("hoist move to end position failed") from e
                # endregion

                # region 任务结束放导板
                try:
                    self._check_stop()
                    self.rtg_service.flipper_left(1)
                    self.rtg_service.flipper_right(1)
                except RtgWorkFlowException as e:
                    self._raise_ct_exception(e)  
                    self.logger.warning(f"flipper unresponded")
                    self.logger.warning(f"Exception {traceback.format_exc()}")                   
                except Exception as e:
                    self.logger.warning(f"flipper unresponded")
                    self.logger.warning(f"Exception {traceback.format_exc()}")
                    raise RtgWorkFlowException(
                        "flipper unresponded"
                    ) from e
                # endregion

                time.sleep(0.003)
                # todo check complete position
                self.action_feedback(state=RtgActionStatusEnum.COMPLETE)

            except RtgWorkFlowException as e:
                self.logger.error(f"action abort: {repr(e)}", exc_info=True)
                self.action_feedback(
                    state=RtgActionStatusEnum.ABORT, err=f"action abort, code: {e.err_code}"
                )
                if e.err_code is not None:
                    self._raise_ct_exception(e)   
                return
            except Exception as e:
                self.logger.error(f"action failed: {repr(e)}", exc_info=True)
                self.action_feedback(
                    state=RtgActionStatusEnum.ABORT, err=f"action faild, unknown error"
                )
                return
            finally:
                task_recorder.set_end(end_time=time.time())
                if (task_recorder.end_time-task_recorder.start_time) > 10.0:
                    task_recorder.save_record() # 筛选执行时间有效的任务保存
                self._clear()

    def _require_mc_confirm(self):
        self.ctx.monitor_confirm = None # 请求监控确认前清空一次
        self.ctx.move_step = RtgMoveStepEnum.WAITING_CONFIRM
        self.action_feedback(state=RtgActionStatusEnum.RUNNING)
        # TODO 待确认超时判断
        # wait_confirm_count = 1
        while True:
            time.sleep(0.04)
            # wait_confirm_count += 1
            if self.ctx.monitor_confirm:
                self.logger.info("recived confirm, action continue")
                self.ctx.monitor_confirm = None
                self.ctx.confirm_flag = True
                break
            if self.ctx.stop_flag:
                self.logger.info("got stop flag")
                raise RtgWorkFlowException('got stop signal')
            
            # if wait_confirm_count > 3000: # 等待120s
            #     raise RtgWorkFlowException('wait confirm timeout',)
                

    def _require_mc_switch_action_mode(self, current_action: CurrentAction):
        ct003_msg = self.create_send_msg(
            ApiMsgNameEnum.CT003,
            self.MC_receiver,
            data=ModeSwitchRequest(
                task_id=current_action.task_id,
                request_mode=ActionModeEnum.MANUAL.value,
                request_reason="recv task mode manual", 
            ),
        )
        self.send_msg(ct003_msg)

    def _check_stop(self):
        if self.ctx.stop_flag:
            self.logger.info(f'got stop flag, current_action: {self.ctx.current_action}')
            raise RtgWorkFlowException("stop flag is set")

    def _get_hoist_lower_height(
        self, current_action: CurrentAction, target_position: WorkPosition
    ):
        if current_action.action_type == ActionTypeEnum.PICK.value:
            offset = 1.0  
        elif current_action.action_type == ActionTypeEnum.LAND.value and current_action.target_position.position_type == PositionTypeEnum.CT:
            offset = 1.5
        elif current_action.action_type == ActionTypeEnum.LAND.value and current_action.target_position.position_type == PositionTypeEnum.CY:
            offset = 0.2

        if current_action.action_type == ActionTypeEnum.PARK.value:
            return min(target_position.hoist_height, self.ctx.hoist_top_stop_height)
        else:
            match current_action.action_mode:
                case ActionModeEnum.AUTO.value:
                    return min(target_position.hoist_height + offset, self.ctx.hoist_top_stop_height)
                case ActionModeEnum.SEMI_AUTO.value:
                    match target_position.position_type:
                        case PositionTypeEnum.CY.value:
                            return current_action.stack_safety_height
                        case PositionTypeEnum.CT.value:
                            return current_action.truck_safety_height
                        case _:
                            return 20.0
                case ActionModeEnum.SUPERVISE.value:
                    return  target_position.hoist_height + offset # 最终要移动到目标高度等待抓放集装箱
                    # return max(
                    #     target_position.hoist_height + offset,
                    #     current_action.supervise_wait_height,
                    # )
                case ActionModeEnum.MANUAL.value:
                    self._require_mc_switch_action_mode(current_action)
                    return None
                case _:# TODO 没有作业模式的时候终止任务
                    return min(target_position.hoist_height + 0.8, self.ctx.hoist_top_stop_height)

    def _get_hoist_lift_height(
        self, current_action: CurrentAction, target_position: WorkPosition
    ):
        if current_action.action_type == ActionTypeEnum.PARK.value:
            return target_position.hoist_height
        else:
            match target_position.position_type:
                case PositionTypeEnum.CY.value:
                    # return current_action.stack_safety_height
                    return self.ctx.hoist_top_stop_height # TODO 修改为上停止位, 区分大/小门框 spreader_move_mode
                case PositionTypeEnum.CT.value:
                    # return current_action.truck_safety_height
                    return self.ctx.hoist_top_stop_height
                case _:
                    return self.ctx.hoist_top_stop_height

    def _auto_landing_type(self):
        current_action = self.ctx.current_action
        target_position = current_action.target_position
        if current_action.action_type == ActionTypeEnum.PICK.value:
            return LandingType.PICK.value
        if target_position.position_type == PositionTypeEnum.CY.value:
            if target_position.hoist_height > 4:
                return LandingType.STACK.value
            else:
                return LandingType.LAND.value
        else:
            return LandingType.LOAD.value
        
    # def _get_safety_distance(self):
    #     current_action = self.ctx.current_action
    #     target_position = current_action.target_position
    #     bay_scan_res: BayScanMsg = self.node.bay_scan_res
    #     row_index = target_position.row_index
    #     dis1 = dis2 = 3
    #     if target_position.row_index > 1:
    #         if bay_scan_res.bay_profile[row_index-2].container_pos[2] >= target_position.hoist_height:
    #             dis1 = abs(self.node.ros_msg_ctx.plc_info_msg.trolley_pos - bay_scan_res.bay_profile[row_index-2].container_pos[1])
    #     if target_position.row_index < 6:
    #         if bay_scan_res.bay_profile[row_index].container_pos[2] >= target_position.hoist_height:
    #             dis2 = abs(self.node.ros_msg_ctx.plc_info_msg.trolley_pos - bay_scan_res.bay_profile[row_index].container_pos[1])
    #     return min(dis1, dis2)

    def _raise_ct_exception(self, e: RtgWorkFlowException):
        if (e.err_code is not None) and (e.err_code in ExceptionCodeEnum.__members__):
            feedback_msg = self.create_send_msg(
                ApiMsgNameEnum.CT007, self.MC_receiver, 
                data=RtgCtException(
                    exception_code= e.err_code,
                    detail=e.detail,
                    happen_time=e.happen_time,
                    has_solved=False,
                    solve_time=0
                )
            )
            self.send_msg(feedback_msg)
            self.msg_cache.set_ct_msg(feedback_msg)

    def _clear(self):
        # region 收尾工作
        # TODO 清理当前动作上下文数据
        self.logger.info("clear action state")
        self.ctx.current_action = None
        self.ctx.move_step = None
        self.ctx.stop_flag = True
        self.ctx.status = WorkFlowStatusEnum.IDLE
        self.ctx.monitor_confirm = None
        self.ctx.confirm_flag = False
        # endregion

