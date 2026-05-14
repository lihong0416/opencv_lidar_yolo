import time
import os
import traceback
from types import MethodType
import numpy as np
from loguru import logger
from loguru._logger import Logger as _Logger
from rtg_common_package.base.rtg_service_base import RtgServiceBase
from rtg_common_package.custom_exception import RtgWorkFlowException, RtgWorkFlowStop
from rtg_common_package.data_objects.enums.api_enum import ApiMsgNameEnum
from rtg_common_package.data_objects.enums.rtg_enum import SpreaderSizeEnum, CtrlCommandEnum, HoistCmdEnum
from rtg_common_package.event import Rtg_event_bus
from rtg_common_package.data_objects.api_msg import CmdSet
from .work_flow_service import RtgWorkFlowContext
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
from ..ros2.controller_api_node import ControllerApiNode
from rtg_common_package.event import ( RtgFeedBackEvent, RepeatLandFeedbackEvent, Rtg_event_bus)
from py_common_package.system.freq_controller import FreqController
from math import pi, sqrt
from .control_utils import *
from rtg_common_package.loggers.logger_utils import create_global_logger, bind_global_logger
from rtg_main_package.utils.Predictor import SinePredictor, LinearPredictor
from rtg_main_package.utils.Fitters import LineFitter, RectFitter

DEBUG_FLAG = True

class RtgService(RtgServiceBase):
    """
    RTG service class that implements the RtgServiceBase interface.
    This class provides methods to control the RTG crane, including moving the hoist, gantry, and trolley,
    as well as picking and landing containers.
    """

    def __init__(self, context: RtgWorkFlowContext, node: ControllerApiNode):
        super().__init__()
        self.spreader_size_count_max = 60
        self.context: RtgWorkFlowContext = context
        self.node: ControllerApiNode = node
        self.last_joystick_gantry_velocity = 0

        self.logger: _Logger = bind_global_logger(log_rotation='00:00', module="RtgService", colorize=False, 
                                log_sink=f"/home/dnt/ws_ros2_rtg/node_logs/RtgService/RtgService.log",
                                log_format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level:<8}</level> | {function}:{line} - <cyan>{message}</cyan>",)

    def activate_trolley(self, direction):
        freq = FreqController(0.02)
        for _ in range(35):
            set_trolley_velocity(source=self, value=0.01*direction)
            freq.update()

    def move_hoist(self, v_max: float, target):
        controller_param = PIDParameters(kp=0.5, ki=0, kd=0, lower=-v_max, upper=v_max)
        controller = PIDController(controller_param)
        start = self.node.ros_msg_ctx.plc_info_msg.hoist_height
        planner = PosPlanner(v=v_max, a=0.11, start=start, end=target)
        t = count = 0
        freq_ctr = FreqController(0.05)
        t0 = time.perf_counter()

        while True:
            t = time.perf_counter() - t0

            # region exit conditions
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowStop("get stop signal",)
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb\
                or self.node.ros_msg_ctx.plc_info_msg.joystick_hoist_fb: # type: ignore
                stop_all(source=self)
                self.logger.info("joystick interrupt")
                raise RtgWorkFlowStop("joystick interrupt", )
            if t > 80:
                self.logger.info("hoist time out")
                stop_all(source=self)
                raise RtgWorkFlowException("hoist time out", err_code=ExceptionCodeEnum.E117.value)
            if (not self.node.ros_msg_ctx.plc_info_msg.hoist_run_permit_up) and (start < target):
                stop_all(source=self)
                time.sleep(0.05)
                if self.node.ros_msg_ctx.plc_info_msg.hoist_height > 20.8:
                    break
                if not self._wait_permit("hoist_run_permit_up"): # 等待permit
                    raise RtgWorkFlowException("hoist up banned by PLC", err_code=ExceptionCodeEnum.E122.value)
            if (not self.node.ros_msg_ctx.plc_info_msg.hoist_run_permit_down) and (start > target):
                stop_all(source=self)
                time.sleep(0.05)
                if not self._wait_permit("hoist_run_permit_down"): # 等待permit
                    raise RtgWorkFlowException("hoist down banned by PLC", err_code=ExceptionCodeEnum.E123.value)
            if self.node.ros_msg_ctx.plc_info_msg.hoist_height >= target and abs(self.node.ros_msg_ctx.plc_info_msg.hoist_height-target)<0.05: # type: ignore
                self.logger.info("hosit arrived")
                stop_all(source=self)
                break           
            if self.node.ros_msg_ctx.plc_info_msg.hoist_height >= self.context.hoist_top_stop_height and target > self.context.hoist_top_stop_height and abs(self.node.ros_msg_ctx.plc_info_msg.hoist_velocity)<0.01: # type: ignore
                count += 1
                if count > 50:
                    self.logger.info("arrived upper stop position")
                    stop_all(source=self)
                    break
            else:
                count = 0
            # endregion

            # region reference velocity calculation
            pos_ref = planner.step(t)
            vel_ref = float(controller.calculate_output(pos_ref, self.node.ros_msg_ctx.plc_info_msg.hoist_height)) # type: ignore
            if abs(vel_ref) < 0.03 and vel_ref != 0:
                vel_ref = 0.05 if vel_ref > 0 else -0.05
            if (start < target and vel_ref < 0) or (start > target and vel_ref > 0):
                vel_ref = 0
            # endregion

            # region send control command
            if vel_ref > 0:
                vel_cmd = HoistCmdEnum.LIFT.value 
            elif vel_ref < 0:
                vel_cmd = HoistCmdEnum.DOWN.value  
            else:
                vel_cmd = HoistCmdEnum.STOP.value 

            set_hoist_velocity(source=self, value=vel_ref, command=vel_cmd)
            # endregion

            # region control cycle update
            freq_ctr.update()
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.3f} , ref:{vel_ref:.3f}, cmd:{vel_cmd}, pos:{self.node.ros_msg_ctx.plc_info_msg.hoist_height:.3f}, vel:{self.node.ros_msg_ctx.plc_info_msg.hoist_velocity:.3f}') # type: ignore
            # endregion

    def move_hoist_fast(self, target):
        start = self.node.ros_msg_ctx.plc_info_msg.hoist_height
        direction = np.sign(target-start)
        s, a_acc, a_dec = abs(target-start), 0.12, 0.24
        v_max, v_min = min(1.01, np.sqrt(2*a_acc*s/(1+a_acc/a_dec))), 0.05
        freq_ctr = FreqController(0.05)
        t, count, t0 = 0, 0, time.perf_counter()
        slow_down_flag = False

        self.logger.info(f"move hoist, start={start:.3f}, target={target:.3f}")
        while True:
            t = time.perf_counter() - t0
            pos, vel = self.node.ros_msg_ctx.plc_info_msg.hoist_height, self.node.ros_msg_ctx.plc_info_msg.hoist_velocity # type: ignore

            # exit conditions
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowStop("get stop signal",)
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb \
                or self.node.ros_msg_ctx.plc_info_msg.joystick_hoist_fb: # type: ignore
                stop_all(source=self)
                self.logger.info("joystick interrupt")
                raise RtgWorkFlowStop("joystick interrupt", )
            if t > 80:
                self.logger.info("hoist time out")
                stop_all(source=self)
                raise RtgWorkFlowException("hoist time out", err_code=ExceptionCodeEnum.E117.value)
            if (not self.node.ros_msg_ctx.plc_info_msg.hoist_run_permit_up) and (start < target):
                stop_all(source=self)
                time.sleep(0.05) # 到上停止后无往上permit、
                if self.node.ros_msg_ctx.plc_info_msg.hoist_height > self.context.hoist_top_stop_height:
                    break
                if not self._wait_permit("hoist_run_permit_up"): # 等待permit
                    raise RtgWorkFlowException("hoist up banned by PLC", err_code=ExceptionCodeEnum.E122.value)
            if (not self.node.ros_msg_ctx.plc_info_msg.hoist_run_permit_down) and (start > target):
                stop_all(source=self)
                time.sleep(0.05)
                if not self._wait_permit("hoist_run_permit_down"): # 等待permit
                    raise RtgWorkFlowException("hoist down banned by PLC", err_code=ExceptionCodeEnum.E123.value)
            if self.node.ros_msg_ctx.plc_info_msg.hoist_height >= target and abs(self.node.ros_msg_ctx.plc_info_msg.hoist_height-target)<0.05: # type: ignore
                self.logger.info("hosit arrived")
                stop_all(source=self)
                break
            # TODO 上停止位定义宏
            if pos >= self.context.hoist_top_stop_height and target > self.context.hoist_top_stop_height and abs(vel)<0.01: # type: ignore
                count += 1
                if count > 50:
                    self.logger.info("arrived upper stop position")
                    stop_all(source=self)
                    break
            else:
                count = 0

            # control command
            if vel**2/a_dec/2 + abs(vel)*0.2 < abs(target-pos)-0.2 and (not slow_down_flag):
                vel_ref = v_max
            else:
                vel_ref = v_min
                slow_down_flag = True

            if direction > 0:
                vel_cmd = HoistCmdEnum.LIFT.value 
            elif direction < 0:
                vel_cmd = HoistCmdEnum.DOWN.value 
            else:
                vel_cmd = HoistCmdEnum.STOP.value 

            set_hoist_velocity(source=self, value=vel_ref*direction, command=vel_cmd)

            # control cycle update
            freq_ctr.update()
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.3f} , ref:{vel_ref*direction:.3f}, cmd:{vel_cmd}, pos:{pos:.3f}, vel:{vel:.3f}') # type: ignore
        
        # time.sleep(5) # ensure the hoist has stopped
        # self.logger.info(f"error: {abs(self.node.ros_msg_ctx.plc_info_msg.hoist_height-target):.3f}, consumed time: {t:.2f}")

    def move_trolley(self, v_max: float, target):
        controller_param = PIDParameters(kp=0.55, ki=0, kd=0.2, lower=-v_max, upper=v_max)
        controller = PIDController(controller_param)
        start = self.node.ros_msg_ctx.plc_info_msg.trolley_pos # type: ignore
        planner = PosPlanner(v=v_max, a=0.3, start=start, end=target)
        self.activate_trolley(1 if start < target else -1)
        freq_ctr = FreqController(0.05)
        t0, t = time.perf_counter(), 0 

        while True:
            t = time.perf_counter() - t0

            # region exit conditions
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowStop("got stop signal", )
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb: # type: ignore
                stop_all(source=self)
                self.logger.info("joystick interrupt")
                raise RtgWorkFlowStop("joystick interrupt",)
            if t > 60:
                self.logger.info("trolley timeout")
                stop_all(source=self)
                raise RtgWorkFlowException("trolley timeout", err_code=ExceptionCodeEnum.E117.value)
            if (not self.node.ros_msg_ctx.plc_info_msg.trolley_run_permit_forward) and (start < target):
                stop_all(source=self)
                if not self._wait_permit("trolley_run_permit_forward"): # 等待permit
                    raise RtgWorkFlowException("trolley forward banned by PLC", err_code=ExceptionCodeEnum.E124.value)
            if (not self.node.ros_msg_ctx.plc_info_msg.trolley_run_permit_backward) and (start > target):
                stop_all(source=self)
                if not self._wait_permit("trolley_run_permit_backward"): # 等待permit
                    raise RtgWorkFlowException("trolley backward banned by PLC", err_code=ExceptionCodeEnum.E125.value)
            if abs(self.node.ros_msg_ctx.plc_info_msg.trolley_pos-target) < 0.01 or ((self.node.ros_msg_ctx.plc_info_msg.trolley_pos-target)*(start-target)<0): # type: ignore
                self.logger.info('trolley arrived')
                stop_all(source=self)
                break
            # endregion

            # region reference velocity
            pos_ref = planner.step(t)
            vel_ref = float(controller.calculate_output(pos_ref, self.node.ros_msg_ctx.plc_info_msg.trolley_pos))
            if vel_ref * (target-start) < 0:
                vel_ref = 0
            if abs(vel_ref) < 0.017 and abs(vel_ref) > 0.005:
                vel_ref = 0.017 if vel_ref > 0 else -0.017
            # endregion    
            
            # region send control command
            set_trolley_velocity(source=self, value=vel_ref)
            # endregion

            # region control cycle update
            freq_ctr.update()
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.3f} , ref:{vel_ref:.3f}, pos:{self.node.ros_msg_ctx.plc_info_msg.trolley_pos:.3f}, vel:{self.node.ros_msg_ctx.plc_info_msg.trolley_velocity:.3f}') # type: ignore
            # endregion

    def move_trolley_fast(self, target):
        start = self.node.ros_msg_ctx.plc_info_msg.trolley_pos
        direction = np.sign(target-start)
        s, a = abs(target-start), 0.3
        v_max, v_min = min(1.16, np.sqrt(s*a)), 0.1
        freq_ctr = FreqController(0.05)
        t, t0 = 0, time.perf_counter()
        slow_down_flag = False

        self.logger.info(f"move trolley, start={start:.3f}, target={target:.3f}")
        while True:
            t = time.perf_counter() - t0
            pos, vel = self.node.ros_msg_ctx.plc_info_msg.trolley_pos, self.node.ros_msg_ctx.plc_info_msg.trolley_velocity

            # exit conditions
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowException("got stop signal", "got stop signal")
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb: # type: ignore
                stop_all(source=self)
                self.logger.info("joystick interrupt")
                raise RtgWorkFlowException("joystick interrupt", "joystick interrupt")
            if t > 60:
                self.logger.info("trolley timeout")
                stop_all(source=self)
                raise RtgWorkFlowException("trolley timeout", "trolley timeout")
            if abs(pos-target) < 0.01 or ((pos-target)*(start-target)<0):
                self.logger.info('trolley arrived')
                stop_all(source=self)
                break

            # control command
            if vel**2/a/2+abs(vel)*0.3 < abs(target-pos) and (not slow_down_flag):
                vel_ref = v_max
            else:
                if abs(target-pos) > 0.1:
                    vel_ref = v_min
                else:
                    vel_ref = v_min / 5
                slow_down_flag = True
            set_trolley_velocity(source=self, value=vel_ref*direction)

            # control cycle update
            freq_ctr.update()
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.2f} , ref:{vel_ref:.3f}, pos:{pos:.3f}, vel:{vel:.3f}') # type: ignore
        # time.sleep(5) # ensure the trolley has stopped
        # self.logger.info(f"error: {abs(self.node.ros_msg_ctx.plc_info_msg.trolley_pos-target):.3f}, consumed time: {t:.2f}")  

    def move_gantry(self, v_max: float, target):
        # reset_plc_gantry_pos(source=self, )
        # NOTE 655上参数不同不通用待观察
        # control_param = PIDParameters(kp=0.015, ki=0, kd=0, lower=-0.12, upper=0.12)
        control_param = PIDParameters(kp=0.01, ki=0, kd=0, lower=-0.1, upper=0.1)
        controller = PIDController(control_param)
        gantry_control_param = PIDParameters(kp=0.20, ki=0, kd=0.0, lower=-v_max, upper=v_max)
        gantry_controller = PIDController(gantry_control_param)
        start = self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos
        planner = PosPlanner(v=v_max, a=self.context.gantry_acc_max, start=start, end=target)
        freq_ctr = FreqController(0.05)
        t0, t = time.perf_counter(), 0 
        set_gantry_tension_flag = False
        while True:
            t = time.perf_counter() - t0

            # region slow down velocity limits
            v_left_max, v_right_max = 1.2, -1.2
            v_left_limit, v_right_limit = 1.0, 1.0
            # region 防撞减速
            if self.node.gantry_left_slow:
                v_left_limit = 0.30
            if self.node.gantry_right_slow:
                v_right_limit = 0.3
            if self.node.gantry_left_stop:
                v_left_limit = 0.0
                if self.node.ros_msg_ctx.plc_info_msg.bypass_ls_fb and self.node.ros_msg_ctx.plc_info_msg.general_bypass_fb:
                    v_left_limit = 0.2
            if self.node.gantry_right_stop:
                v_right_limit = 0.0
                if self.node.ros_msg_ctx.plc_info_msg.bypass_ls_fb and self.node.ros_msg_ctx.plc_info_msg.general_bypass_fb:
                    v_right_limit = 0.2
            # end region

            # region 速度判断
            # 左负右正
            v_joystick_gantry_fb = self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb
            v_gantry = 0.25 * (
                self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_1 + \
                self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_2 + \
                self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_3 + \
                self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_4
            )
            # end region

            # region 大车位置校验
            gantry_pos_msg = self.node.ros_msg_ctx.gantry_pos_msg 
            if gantry_pos_msg is not None:               
                block_no, pos_range = self.context.work_area.blocks, sorted(self.context.work_area.work_area)
                # if ("default" not in block_no) and (gantry_pos_msg.block not in block_no):
                if self.node.ros_msg_ctx.plc_info_msg.bypass_ls_fb and self.node.ros_msg_ctx.plc_info_msg.general_bypass_fb:
                    v_left_limit, v_right_limit = 0.2, 0.2 
                    raise RtgWorkFlowException(f"block={gantry_pos_msg.block}|block_area={block_no}|gantry_pos={gantry_pos_msg.gantry_pos}|pos_range={pos_range}", err_code=ExceptionCodeEnum.E105.value)        
                elif (gantry_pos_msg.gantry_pos < pos_range[0]) or (gantry_pos_msg.gantry_pos > pos_range[1]):
                    v_left_limit, v_right_limit = 0.0, 0.0
                    raise RtgWorkFlowException(f"block={gantry_pos_msg.block}|block_area={block_no}|gantry_pos={gantry_pos_msg.gantry_pos}|pos_range={pos_range}", err_code=ExceptionCodeEnum.E105.value)        
                elif (gantry_pos_msg.gantry_pos < pos_range[0]+5.0) or (gantry_pos_msg.gantry_pos > pos_range[1]-5.0):
                    if (gantry_pos_msg.gantry_pos < pos_range[0]+5.0) and (v_joystick_gantry_fb > 0 or v_gantry > 0):
                        v_right_limit = 0.0
                        self.logger.warning(f"v_gantry={v_gantry}|v_joystick_gantry_fb={v_joystick_gantry_fb}|v_left_limit={v_left_limit}|v_right_limit={v_right_limit}|block={gantry_pos_msg.block}|block_area={block_no}|gantry_pos={gantry_pos_msg.gantry_pos}|pos_range={pos_range}", err_code=ExceptionCodeEnum.E105.value)
                        raise RtgWorkFlowException(f"block={gantry_pos_msg.block}|block_area={block_no}|gantry_pos={gantry_pos_msg.gantry_pos}|pos_range={pos_range}", err_code=ExceptionCodeEnum.E105.value)
                    if (gantry_pos_msg.gantry_pos > pos_range[1]-5.0) and (v_joystick_gantry_fb < 0 or v_gantry < 0):
                        v_left_limit = 0.0
                        self.logger.warning(f"v_gantry={v_gantry}|v_joystick_gantry_fb={v_joystick_gantry_fb}|v_left_limit={v_left_limit}|v_right_limit={v_right_limit}|block={gantry_pos_msg.block}|block_area={block_no}|gantry_pos={gantry_pos_msg.gantry_pos}|pos_range={pos_range}", err_code=ExceptionCodeEnum.E105.value)
                        raise RtgWorkFlowException(f"block={gantry_pos_msg.block}|block_area={block_no}|gantry_pos={gantry_pos_msg.gantry_pos}|pos_range={pos_range}", err_code=ExceptionCodeEnum.E105.value)        
                elif (gantry_pos_msg.gantry_pos < pos_range[0]+16.0) or (gantry_pos_msg.gantry_pos > pos_range[1]-16.0):
                    if (gantry_pos_msg.gantry_pos < pos_range[0]+16.0) and (v_joystick_gantry_fb > 0 or v_gantry > 0):
                        v_right_limit = 0.3
                    if (gantry_pos_msg.gantry_pos > pos_range[1]-16.0) and (v_joystick_gantry_fb < 0 or v_gantry < 0):
                        v_left_limit = 0.3
            # 限位旁路，大车限速20%
            if self.node.ros_msg_ctx.plc_info_msg.bypass_ls_fb:
                v_left_limit = min(v_left_limit, 0.2)
                v_right_limit = min(v_right_limit, 0.2)
            # 吊具闭锁，大车限速50%
            if self.node.ros_msg_ctx.plc_info_msg.spreader_lock:
                v_left_limit = min(v_left_limit, 0.5)
                v_right_limit = min(v_right_limit, 0.5)
            # agss过近左限速
            if self.node.ros_msg_ctx.plc_info_msg.agss_left_gsd:
                v_left_limit = min(v_left_limit, 0.2)
            # agss过近右限速
            if self.node.ros_msg_ctx.plc_info_msg.agss_right_gsd:
                v_right_limit = min(v_right_limit, 0.2)
            # 取电小车边缘限速
            if self.node.ros_msg_ctx.plc_info_msg.aptt_gsd:
                v_left_limit = min(v_left_limit, 0.1)
                v_right_limit = min(v_right_limit, 0.1)
            # 通用旁路，大车限速20%
            if self.node.ros_msg_ctx.plc_info_msg.general_bypass_fb:
                v_left_limit = min(v_left_limit, 0.2)
                v_right_limit = min(v_right_limit, 0.2)
            # 远控设置限速20%
            if self.node.ros_msg_ctx.plc_info_msg.speed_limit:
                v_left_limit = min(v_left_limit, 0.2)
                v_right_limit = min(v_right_limit, 0.2)
            # 吊具不在上停止位置/小车不在车道，大车限速10%
            if self.node.ros_msg_ctx.plc_info_msg.spreader_not_top_limit:
                v_left_limit = min(v_left_limit, 0.1)
                v_right_limit = min(v_right_limit, 0.1)


            gantry_controller.parameters.lower = max(-v_max, v_right_max*v_right_limit)
            gantry_controller.parameters.upper = min(v_max, v_left_max*v_left_limit)
            # endregion

            # region preception data sampling
            agss1, agss2, = self.node.ros_msg_ctx.plc_info_msg.agss1, self.node.ros_msg_ctx.plc_info_msg.agss2
            agss_max, agss_min, agss_avg, yaw = max(agss1, agss2), min(agss1, agss2), agss1/2.+agss2/2., agss1-agss2
            gantry_pos, gantry_angle, gantry_deviation = self.node.ros_msg_ctx.gantry_pos_msg.gantry_pos, self.node.ros_msg_ctx.gantry_pos_msg.gantry_angle, self.node.ros_msg_ctx.gantry_pos_msg.gantry_deviation
            vl_fb, vr_fb = self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_1, self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_3
            # endregion

            # region exit condition
            if (agss_max>1050) or (agss_min<750) or (abs(yaw)>150 and t < 1):
                raise RtgWorkFlowException(f"{gantry_deviation}|[-0.125, 0.125]", err_code=ExceptionCodeEnum.E106.value)
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowStop("got stop signal",)
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb \
                or self.node.ros_msg_ctx.plc_info_msg.joystick_hoist_fb:
                stop_all(source=self)
                self.logger.info("joystick interrupt")
                raise RtgWorkFlowStop("joystick interrupt", )
            if (not self.node.ros_msg_ctx.plc_info_msg.gantry_run_permit_left) and (start < target):
                stop_all(source=self)
                if not self._wait_permit("gantry_run_permit_left"): # 等待permit
                    raise RtgWorkFlowException("gantry left banned by PLC", err_code=ExceptionCodeEnum.E120.value)
            if (not self.node.ros_msg_ctx.plc_info_msg.gantry_run_permit_right) and (start > target):
                stop_all(source=self)
                if not self._wait_permit("gantry_run_permit_right"): # 等待permit
                    raise RtgWorkFlowException("gantry right banned by PLC", err_code=ExceptionCodeEnum.E121.value)
            if t > max(100, abs(start-target)/0.5):
                stop_all(source=self)
                self.logger.info('gantry timeout')
                raise RtgWorkFlowException("gantry timeout", err_code=ExceptionCodeEnum.E117.value)
            if (abs(gantry_pos-target) < 0.02) or (((gantry_pos-target)*(start-target)<0) and t > 5):  
                stop_all(source=self)
                self.logger.info('gantry arrivied')
                break
            # endregion

            # region reference velocity calculation
            # translational velocity
            pos_ref = planner.step(t)
            v = float(-gantry_controller.calculate_output(pos_ref, gantry_pos))

            yaw_target = 0
            if agss_avg < 875 and v < 0:
                yaw_target = 100
            elif agss_avg > 925 and v < 0:
                yaw_target = -100
            if agss_avg < 875 and v > 0:
                yaw_target = -100
            elif agss_avg > 925 and v > 0:
                yaw_target = 100
            if abs(gantry_pos-target) < 1:
                yaw_target = 0
            
            # correction limit
            correction = float(controller.calculate_output(yaw_target, yaw))
            if abs(correction) > abs(v):
                correction = abs(v) if correction > 0 else -(abs(v))
            if abs(gantry_pos-target) < 0.2:
                correction = 0
            if (abs(gantry_pos-target) < 1.0) and (not set_gantry_tension_flag):
                set_gantry_tension(source=self, value=1)
                set_gantry_tension_flag = True
                
            if abs(v) < 0.05 : # TODO: 
                v = 0.05 if start > target else -0.05
            # endregion

            # region send control command
            vl, vr = v-correction, v+correction
            set_gantry_velocity(source=self, vl=vl, vr=vr)
            # endregion

            # region control cycle update
            freq_ctr.update()
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.3f} , vl:{vl:.3f}, vr:{vr:.3f}, pos:{gantry_pos:.3f}, yaw:{yaw}, dev:{agss_avg}, target:{yaw_target}, vl_fb:{vl_fb:.3f}, vr_fb:{vr_fb:.3f}')
            # endregion

    def move_gantry_pulse(self, v, h):
        v = min(0.1, max(-0.1, v))
        h = min(h, 2.5)
        t0, t = time.perf_counter(), 0 
        freq_ctr = FreqController(0.01)
        while t < h:
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowStop("got stop signal",)
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb \
                or self.node.ros_msg_ctx.plc_info_msg.joystick_hoist_fb:
                stop_all(source=self)
                self.logger.info("joystick interrupt")
                raise RtgWorkFlowStop("joystick interrupt", )
            if (not self.node.ros_msg_ctx.plc_info_msg.gantry_run_permit_left) and (v < 0):
                stop_all(source=self)
                if not self._wait_permit("gantry_run_permit_left"): # 等待permit
                    raise RtgWorkFlowException("gantry left banned by PLC", err_code=ExceptionCodeEnum.E120.value)
            if (not self.node.ros_msg_ctx.plc_info_msg.gantry_run_permit_right) and (v > 0):
                stop_all(source=self)
                if not self._wait_permit("gantry_run_permit_right"): # 等待permit
                    raise RtgWorkFlowException("gantry right banned by PLC", err_code=ExceptionCodeEnum.E121.value)
            t = time.perf_counter() - t0
            set_gantry_velocity(source=self, vl=v, vr=v)
            freq_ctr.update()
        set_gantry_velocity(source=self, vl=0.0, vr=0.0)
 
    def move_gantry_alignment(self, s):
        self.reset_gantry_encoder()
        freq_ctr = FreqController(0.05)
        v = 0.05 if s > 0 else -0.05
        t0 = time.time()
        while True:
            t = time.time() - t0

            if t > 30:
                stop_all(source=self)
                self.logger.info('gantry alignment timeouts')
                raise RtgWorkFlowException('gantry alignment timeouts')
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowStop("got stop signal",)
            if abs(abs(self.node.ros_msg_ctx.plc_info_msg.gantry_pos) - abs(s))<0.01 or abs(self.node.ros_msg_ctx.plc_info_msg.gantry_pos)>abs(s):
                stop_all(source=self)
                self.logger.info('gantry arrived')
                break
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb \
                or self.node.ros_msg_ctx.plc_info_msg.joystick_hoist_fb:
                stop_all(source=self)
                self.logger.info("joystick interrupt")
                raise RtgWorkFlowStop("joystick interrupt", )
            if (not self.node.ros_msg_ctx.plc_info_msg.gantry_run_permit_left) and (s < 0):
                stop_all(source=self)
                if not self._wait_permit("gantry_run_permit_left"): # 等待permit
                    raise RtgWorkFlowException("gantry left banned by PLC", err_code=ExceptionCodeEnum.E120.value)
            if (not self.node.ros_msg_ctx.plc_info_msg.gantry_run_permit_right) and (s > 0):
                stop_all(source=self)
                if not self._wait_permit("gantry_run_permit_right"): # 等待permit
                    raise RtgWorkFlowException("gantry right banned by PLC", err_code=ExceptionCodeEnum.E121.value)
                
            set_gantry_velocity(source=self, vl=v, vr=v)
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.2f}, pos:{self.node.ros_msg_ctx.plc_info_msg.gantry_pos:.3f}')
            freq_ctr.update()
            
    def move_trolley_pulse(self, v, h):
        v = min(0.1, max(-0.1, v))
        h = min(h, 2.5)
        t0, t = time.perf_counter(), 0 
        freq_ctr = FreqController(0.01)
        while t < h:
            t = time.perf_counter() - t0
            set_trolley_velocity(source=self, value=v)
            freq_ctr.update()
        set_trolley_velocity(source=self, value=0)

    def spreader_action(self, zeta):
        if self.node.ros_msg_ctx.plc_info_msg is None:
            return 
        if abs(zeta)>0.5:
            self.logger.warning(f"set zeta value from {zeta} to 0.5")
            zeta = np.sign(zeta) * 0.5
        skew_pos = self.node.ros_msg_ctx.plc_info_msg.skew_pos
        target_skew_pos = skew_pos + (zeta / 5.0 * 175)

        self.logger.info(f"start set target skew pos={target_skew_pos}, now skew pos={skew_pos}")

        h = 30
        t0, t = time.perf_counter(), 0 
        freq_ctrl = FreqController(0.2)

        if (350<target_skew_pos<650) and abs(skew_pos-target_skew_pos)>5.0:
            set_skew_pos(source=self, target_pos=target_skew_pos)
            while (t<h) :
                t = time.perf_counter() - t0
                freq_ctrl.update()
                skew_pos = self.node.ros_msg_ctx.plc_info_msg.skew_pos
                self.logger.info(f"target skew pos={target_skew_pos}, now skew pos={skew_pos}")

                if abs(skew_pos-target_skew_pos)<3.0:
                    self.logger.info(f"end set target skew pos={target_skew_pos}, now skew pos={skew_pos}")
                    break

                if self.context.stop_flag:
                    stop_all(source=self)
                    self.logger.info("got stop signal")
                    raise RtgWorkFlowStop('got stop signal')

                if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb\
                    or self.node.ros_msg_ctx.plc_info_msg.joystick_hoist_fb: # type: ignore
                    stop_all(source=self)
                    self.logger.info("joystick interrupt")
                    raise RtgWorkFlowStop("joystick interrupt", )
                            
            set_skew_pos(source=self, target_pos=0)
        else:
            self.logger.warning(f"donot need set skew pos, target_skew_pos={target_skew_pos} = now={skew_pos}")   

    def spreader_action_pulse(self, direction, h):
        h = min(h, 2.5)
        t0, t = time.perf_counter(), 0 
        freq_ctrl = FreqController(0.01)
        start_spreader_action(source=self, direction=direction)
        while t < h:
            t = time.perf_counter() - t0
            freq_ctrl.update()
        stop_spreader_action(source=self, direction=direction)

    def move_trolley_anti_swing(self, v_max, target):
        if self.node.ros_msg_ctx.plc_info_msg.hoist_height > 20.8:
            self.move_trolley(v_max, target)
            return 
        l = 21-self.node.ros_msg_ctx.plc_info_msg.hoist_height
        if self.node.ros_msg_ctx.plc_info_msg.spreader_weight > 5:
            l -= 0.55
        # if self.node.ros_msg_ctx.plc_info_msg.spreader_lock:
        #     l += 2.6 / 2.0

        planner = VelPlanner(V=v_max, a=v_max/(2*pi*sqrt(l/9.81)), start=self.node.ros_msg_ctx.plc_info_msg.trolley_pos, end=target) # type: ignore
        t0, t = time.perf_counter(), 0 
        freq_ctr = FreqController(0.05)

        # if self.node.ros_msg_ctx.plc_info_msg.trolley_pos < target: # type: ignores
        #     # self.move_trolley_pulse(0.1, 0.5)
        #     self.activate_trolley(1)
        # else:
        #     # self.move_trolley_pulse(-0.1, 0.5)
        #     self.activate_trolley(-1)

        while True:
            t = time.perf_counter() - t0
            
            # exit conditions
            # if self.context.stop_flag:
            #     stop_all(source=self)
            #     self.logger.info("got stop signal")
            #     raise RtgWorkFlowException("got stop signal", "get stop signal")
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb: # type: ignore
                stop_all(source=self) 
                self.logger.info("joystick interrupt")
                raise RtgWorkFlowStop("joystick interrupt",)
            if t>60:
                stop_all(source=self)
                break

            vel_ref = planner.step(t)
                
            # send control command
            set_trolley_velocity(source=self, value=vel_ref)
            if DEBUG_FLAG:
                self.logger.info(f'move trolley: t:{t:.2f} , ref:{vel_ref:.3f}, pos:{self.node.ros_msg_ctx.plc_info_msg.trolley_pos:.3f}, angle:{self.node.ros_msg_ctx.spreader_pos_msg.spreader_theta:.3f}, vel:{self.node.ros_msg_ctx.plc_info_msg.trolley_velocity:.3f}') # type: ignore
            freq_ctr.update()

    def move_trolley_anti_sway_1(self, target):
        start = self.node.ros_msg_ctx.plc_info_msg.trolley_pos
        l = 21-self.node.ros_msg_ctx.plc_info_msg.hoist_height
        T = 2*np.pi*np.sqrt(l/9.81)
        s = abs(target-start)
        v, a = calc_anti_sway_profile(s, T)
        t1, t2, t3 = T, T + (s-v**2/a)/v, 2*T + (s-v**2/a)/v
        drct = 1 if target-start > 0 else -1
        t0, t = time.perf_counter(), 0.3
        freq_ctr = FreqController(0.05)

        while True:
            t = time.perf_counter()- t0 + 0.3
            pos, vel = self.node.ros_msg_ctx.plc_info_msg.trolley_pos, self.node.ros_msg_ctx.plc_info_msg.trolley_velocity

            # exit conditions
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb: # type: ignore
                    stop_all(source=self) 
                    self.logger.info("joystick interrupt")
                    raise RtgWorkFlowStop("joystick interrupt",)
            if t > 60:
                stop_all(source=self) 
                self.logger.info("trolley timeout")
                raise RtgWorkFlowStop("trolley timeout",)
            if abs(pos-target) < 0.01:
                stop_all(source=self) 
                self.logger.info("trolley arrived")
                break

            # velocity profile
            if t < t1:
                u = a*t
            elif t1 <= t < t2:
                u = v
            elif t2 <= t < t3:
                u = v - a*(t-t2)
            elif t3 <= t:
                u = 0

            # end correction
            if t > t1 and u < 0.07 and abs(pos-target) > 0.01:
                u = 0.07

            # control cycle update
            u *= drct
            set_trolley_velocity(source=self, value=u)
            freq_ctr.update()
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.3f}, u:{u:.3f}, pos:{pos:.3f}, vel:{vel:.3f}')

    def move_trolley_anti_sway_2(self, target):
        start = self.node.ros_msg_ctx.plc_info_msg.trolley_pos
        correction = 0
        if 4 <= abs(target-start) < 6:
            correction = 0.01
        elif abs(target-start) >= 6:
            correction = 0.02
        if start < target:
            target -= correction
        elif start > target:
            target += correction
        else:
            return
        l = 21.-self.node.ros_msg_ctx.plc_info_msg.hoist_height
        T = 2*np.pi*np.sqrt(l/9.81)
        s = abs(target-start)
        v, a = calc_anti_sway_profile(s, T)
        t1, t2 = T, T + (s-v**2/a)/v
        drct = 1 if target-start > 0 else -1
        t0, t = time.perf_counter(), 0
        freq_ctr = FreqController(0.05)
        decel_flag = False
        arr_flag = False
        t_dec = t2

        while True:
            t = time.perf_counter()- t0
            pos, vel = self.node.ros_msg_ctx.plc_info_msg.trolley_pos, self.node.ros_msg_ctx.plc_info_msg.trolley_velocity
            angle = 0

            # exit conditions
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or self.node.ros_msg_ctx.plc_info_msg.joystick_trolley_fb: # type: ignore
                    stop_all(source=self) 
                    self.logger.info("joystick interrupt")
                    raise RtgWorkFlowStop("joystick interrupt",)
            if t > 60:
                stop_all(source=self) 
                self.logger.info("trolley timeout")
                raise RtgWorkFlowStop("trolley timeout",)
            if abs(pos-target) < 1 and abs(vel)<0.01:
                stop_all(source=self) 
                self.logger.info("trolley arrived")
                break

            # velocity profile
            if t < t1:
                u = a*t
            else:
                u = v
                v_ = max(v, abs(vel))
                ds = min(0.5, v_*0.4)
                if v_*v_/2/a+ds >= abs(target-pos) and (not decel_flag):
                    decel_flag = True
                    t_dec = t
                if decel_flag and t >= t_dec:
                    u = max(0, v - a*(t-t_dec))

            # end correction
            if t > t1 and u < 0.06 and abs(pos-target) > 0.01:
                u = 0.06
            if abs(pos-target) < 0.02 or arr_flag:
                arr_flag = True
                u = 0

            # control cycle update
            u *= drct
            set_trolley_velocity(source=self, value=u)
            freq_ctr.update()
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.3f}, u:{u:.3f}, pos:{pos:.3f}, vel:{vel:.3f}, angle:{angle:.4f}')

    def pick_ctrl(self, target):
        t0, t = time.perf_counter(), 0 
        trolley_flag, gantry_flag, angle_flag = False, False, False
        gantry_correction_count, trolley_correction_count, angle_correction_count = 0, 0, 0
        x_bar, y_bar, theta_bar = 0, 0, 0
        x, y, theta = 0, 0, 0
        windows = 0
        miss_count = 0
        fitter = RectFitter(
            spreader_20_flag=self.node.ros_msg_ctx.plc_info_msg.spreader_20f,
            spreader_40_flag=self.node.ros_msg_ctx.plc_info_msg.spreader_40f,
            output_height=1.0
        )
        while True:
            t = time.perf_counter() - t0

            # exit conditions
            if self.node.ros_msg_ctx.plc_info_msg.spreader_landed == True: # type:ignore
                self.logger.info("got land signal")
                stop_all(source=self)
                time.sleep(1)
                Rtg_event_bus.send(RtgFeedBackEvent(source=self, msg_type=ApiMsgNameEnum.CT001, 
                    data=[CmdSet(cmd=CtrlCommandEnum.TWIST_LOCK.value, value=1)]))
                self.logger.info('send twist lock signal')
                lock_count = 0
                while not self.node.ros_msg_ctx.plc_info_msg.spreader_lock:
                    if lock_count > 30:
                        raise RtgWorkFlowException('lock unresponded', err_code=ExceptionCodeEnum.E117.value)
                    lock_count += 1
                    time.sleep(0.1)
                self.logger.info('get stable twist lock state')
                return True
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowStop('got stop flag',)
            # if self.node.ros_msg_ctx.plc_info_msg.hoist_height < target - 1:
            #     stop_all(source=self)
            #     self.logger.info("illegal pick height")
            #     raise RtgWorkFlowException("illegal pick height")
            if trolley_correction_count >= 8:
                stop_all(source=self)
                self.logger.info("trolley correction times > 8")
                raise RtgWorkFlowStop('unable to land cntr',)
            if t > 45:
                stop_all(source=self)
                self.logger.info("pick task timeout")
                raise RtgWorkFlowException('task timeout', err_code=ExceptionCodeEnum.E117.value)
            
            if windows >= 35 and abs(x_bar / windows) > 0.07 and self.node.ros_msg_ctx.plc_info_msg.trolley_pos < 1:
                stop_all(source=self)
                self.logger.info(f'unable to pick the ctnr on truck, x_pos={abs(x_bar / windows)}')
                raise RtgWorkFlowException('unable to pick the ctnr on truck', err_code=ExceptionCodeEnum.E126.value)
            
            stack_land_pos = self.node.ros_msg_ctx.stack_land_vision_msg
            if len(stack_land_pos.corner_ld) + len(stack_land_pos.corner_lu) + \
                len(stack_land_pos.corner_rd) + len(stack_land_pos.corner_ru) < 4:
                miss_count += 1
            else:
                miss_count = 0
            if miss_count > 30 and (not (trolley_flag and gantry_flag and angle_flag)):
                stop_all(source=self)
                self.logger.info('detection fault')
                raise RtgWorkFlowException('detection fault', err_code=ExceptionCodeEnum.E126.value)

            # special condition
            if gantry_correction_count >= 8:
                gantry_flag = True
            if angle_correction_count >= 5:
                angle_flag = True

            # rectangular fitting
            stack_land_pos = self.node.ros_msg_ctx.stack_land_vision_msg
            if len(stack_land_pos.corner_ld) + len(stack_land_pos.corner_lu) + len(stack_land_pos.corner_rd) + len(stack_land_pos.corner_ru) >= 6:
                x, y, theta = fitter.fit(
                    lu = stack_land_pos.corner_lu,
                    ld = stack_land_pos.corner_ld,
                    ru = stack_land_pos.corner_ru,
                    rd = stack_land_pos.corner_rd,
                )
            if windows < 35:
                    x_bar += x
                    y_bar += y
                    theta_bar += theta
                    windows += 1

            # correction        
            if windows == 35:
                if abs(y_bar / windows) > 0.04 and trolley_flag == False:
                    trolley_flag = True
                    # self.move_trolley_pulse(-0.05 if y_bar > 0 else 0.05, 0.8)
                    self.logger.info(f'trolley {"backward" if y_bar > 0 else "forward"}, error:{y_bar / windows}')
                    self.move_trolley(
                        v_max=0.017,
                        target=self.node.ros_msg_ctx.plc_info_msg.trolley_pos - (y_bar / windows)
                    )
                    windows = 0
                    x_bar, y_bar, theta_bar = 0, 0, 0
                    continue
                else:
                    trolley_flag = True

                if abs(x_bar / windows) > 0.05 and gantry_flag == False and self.node.ros_msg_ctx.plc_info_msg.trolley_pos > 1:
                    gantry_correction_count += 1
                    self.move_gantry_pulse(0.1 if x_bar > 0 else -0.1, 1.2)
                    self.logger.info(f'gantry {"right" if x_bar > 0 else "left"}, error:{x_bar / windows}')
                    windows = 0
                    x_bar, y_bar, theta_bar = 0, 0, 0
                    continue
                else:
                    gantry_flag = True

                if abs(theta_bar)*180.0/pi/windows > .2 and angle_flag == False:
                    angle_correction_count += 1
                    self.spreader_action_pulse(2 if theta_bar > 0 else 1, .1)
                    # self.spreader_action(np.rad2deg(theta_bar/windows))
                    # angle_flag = True
                    self.logger.info(f'spreader {"right" if theta_bar > 0 else "left"}: error:{np.rad2deg(theta_bar/windows)}')
                    windows = 0
                    x_bar, y_bar, theta_bar = 0, 0, 0
                    continue
                else:
                    angle_flag = True

            vel_ref = -0.08 if (trolley_flag and gantry_flag and angle_flag) else 0.0
            # vel_cmd = HoistCmdEnum.DOWN.value  if vel_ref < 0 else HoistCmdEnum.STOP.value 
            if (vel_ref < 0) or gantry_flag:
            # or (0.0<abs(x)<0.03 and 0.0<abs(y)<0.03 and 0.0<abs(np.rad2deg(theta))<0.2): 
                vel_cmd = HoistCmdEnum.DOWN.value  # 判断微调次数提前开制动器
            else:
                vel_cmd = HoistCmdEnum.STOP.value 

            if (vel_ref < 0.0) and (x > 0.1) and (y > 0.1) and (abs(np.rad2deg(theta)) > 0.6):
                stop_all(source=self)
                self.logger.warning(f'unable to pick the ctnr on truck, x_pos={x}, y_pos={y},')
                raise RtgWorkFlowException('unable to pick the ctnr on truck', err_code=ExceptionCodeEnum.E126.value)
            
            set_hoist_velocity(source=self, value=vel_ref, command=vel_cmd)
            time.sleep(0.05)

            if DEBUG_FLAG:
                self.logger.info(f'x:{x:.3f}, y:{y:.3f}, theta:{np.rad2deg(theta)}, vel_cmd:{vel_cmd}')

    def ground_ctrl(self, object_height, repeat_limits=3):
        t0, t = time.perf_counter(), 0 
        start_height = self.node.ros_msg_ctx.plc_info_msg.hoist_height   
        trolley_flag, gantry_flag, angle_flag, land_flag = False, False, False, False
        gantry_correction_count, trolley_correction_count, angle_correction_count, retry_count = 0, 0, 0, 0
        fitter = RectFitter(
            spreader_20_flag=self.node.ros_msg_ctx.plc_info_msg.spreader_20f,
            spreader_40_flag=self.node.ros_msg_ctx.plc_info_msg.spreader_40f,
            output_height=object_height+0.17
        )
        x, y, theta, window_len, b_z = 0, 0, 0, 0, 0
        x_window, y_window, theta_window = [], [], []    
        window_len_target = 60    
        predictor = SinePredictor(10)
        while True:
            t = time.perf_counter() - t0

            # exit conditions
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowStop('got stop signal')
            if self.node.ros_msg_ctx.plc_info_msg.spreader_landed == True:
                self.logger.info("got land signal")
                stop_all(source=self)
                time.sleep(2) # 等待检测结果
                self.logger.warning(f"vision_land_fault ={self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault}")
                if self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault == 0:
                    Rtg_event_bus.send(RtgFeedBackEvent(source=self, msg_type=ApiMsgNameEnum.CT001, 
                        data=[CmdSet(cmd=CtrlCommandEnum.TWIST_LOCK.value, value=0)]))
                    self.logger.info('send twist unlock signal')
                    lock_count = 0
                    while not self.node.ros_msg_ctx.plc_info_msg.spreader_unlock:
                        if lock_count > 30:
                            raise RtgWorkFlowException('unlock unresponded', ExceptionCodeEnum.E117.value)
                        lock_count += 1
                        time.sleep(0.1)
                    self.logger.info('get stable twist unlock state')
                    self._refresh_land_row_pos()
                    return True
                elif (self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault != 0) and (retry_count < repeat_limits):
                    self.logger.warning(f"repeat land vision land fault={self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault}")
                    stack_land_pos = self.node.ros_msg_ctx.stack_land_vision_msg
                    left_yratio, right_yratio = 1.0, 1.0
                    if stack_land_pos.line_lu and stack_land_pos.line_ld and stack_land_pos.line_ru and stack_land_pos.line_rd: 
                        left_yratio, right_yratio = fitter.cal_line_ratio(
                            lu = stack_land_pos.line_lu,
                            ld = stack_land_pos.line_ld,
                            ru = stack_land_pos.line_ru,
                            rd = stack_land_pos.line_rd,
                        )

                    if retry_count < 1:
                        self.move_hoist(0.2, start_height)
                    else: # 一次开底不好移动到上停止平稳吊具
                        self.move_hoist_fast(self.context.hoist_top_stop_height)
                        time.sleep(5)
                        if (left_yratio  > 2.0) or (right_yratio < 0.5): # 需要吊具右旋
                            self.spreader_action_pulse(2, .15)
                        elif (left_yratio  < 0.5) or (right_yratio > 2.0):
                            self.spreader_action_pulse(1, .15)
                        self.move_hoist_fast(start_height)

                    if (left_yratio  > 2.0) or (right_yratio < 0.5): # 需要吊具右旋
                        self.spreader_action_pulse(2, .15)
                    elif (left_yratio  < 0.5) or (right_yratio > 2.0):
                        self.spreader_action_pulse(1, .15)

                    time.sleep(2)
                    retry_count += 1
                    Rtg_event_bus.send(RepeatLandFeedbackEvent(self, retry_count))
                    t0, t = time.perf_counter(), 0         
                    trolley_flag, gantry_flag, angle_flag, land_flag = False, False, False, False
                    gantry_correction_count, trolley_correction_count, angle_correction_count = 0, 0, 0
                    x, y, theta, window_len, count = 0, 0, 0, 0, 0
                    x_window, y_window, theta_window = [], [], []
                    window_len_target = 60
                    continue                    
                elif(self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault != 0) and (retry_count >= repeat_limits):
                    self.logger.info(f'ran out of retry chances, retry count: {retry_count}')
                    raise RtgWorkFlowException(f'stack land out of retry chances, vision_land_fault={self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault}', err_code=ExceptionCodeEnum.E117.value)                    
            # rectanglur fitting
            stack_land_pos = self.node.ros_msg_ctx.stack_land_vision_msg
            if stack_land_pos.line_lu and stack_land_pos.line_ld and stack_land_pos.line_ru and stack_land_pos.line_rd: 
                x, y, theta = fitter.fit(
                    lu = stack_land_pos.line_lu,
                    ld = stack_land_pos.line_ld,
                    ru = stack_land_pos.line_ru,
                    rd = stack_land_pos.line_rd,
                )
            if window_len < window_len_target:
                x_window.append(x)
                y_window.append(y)
                theta_window.append(theta)
                window_len += 1

            # special conditions
            if t > 180:
                gantry_flag = True
                trolley_flag = True
                angle_flag = True
            if angle_correction_count >= 10 and abs(b_z) < .5:
                angle_flag = True
            if angle_correction_count >= 15 and abs(b_z) < 1:
                angle_flag = True
            if angle_correction_count >= 30 and abs(b_z) < 1.5:
                angle_flag = True
            if gantry_correction_count >= 8:
                gantry_flag = True

            # correction        
            if window_len == window_len_target:
                if not trolley_flag:
                    hoist_lenght = self.context.hoist_top_stop_height-self.node.ros_msg_ctx.plc_info_msg.hoist_height
                    (A_x, omega_x, psi_x, b_x), t_x = predictor.predict(np.array(x_window), l=hoist_lenght), t
                    self.logger.info(f'gantry error: T:{2*np.pi/omega_x:.2f}, A:{A_x:.3f}, b:{b_x:.3f}')
                    if abs(b_x) > 0.030 and gantry_flag == False:
                        gantry_correction_count += 1
                        self.move_gantry_pulse(0.1 if b_x>0 else -0.1, 1.2)
                        self.logger.info(f'gantry {"right" if b_x>0 else "left"}')
                        x_window, y_window, theta_window = [], [], []
                        window_len = 0
                        continue
                    else:
                        window_len_target = 30
                        gantry_flag = True

                if not trolley_flag:
                    (A_z, omega_z, psi_z, b_z), t_z = predictor.predict(np.array(theta_window)), t
                    self.logger.info(f'angle error: T:{2*np.pi/omega_z:.2f}, A:{np.rad2deg(A_z):.3f}, b:{np.rad2deg(b_z):.3f}')
                    if np.rad2deg(abs(b_z)) > .12 and angle_flag == False:
                        angle_correction_count += 1
                        while -0.2 < np.cos(omega_z * (t - t_z + 0.8) + psi_z) < 0.2:
                            t = time.perf_counter() - t0
                            time.sleep(0.01)
                        self.spreader_action_pulse(2 if b_z>0 else 1, .15)
                        # self.spreader_action(np.rad2deg(b_z))
                        # angle_flag = True
                        self.logger.info(f'spreader {"right" if b_z>0 else "left"}')
                        x_window, y_window, theta_window = [], [], []
                        window_len = 0
                        continue
                    else:
                        window_len_target = 60
                        angle_flag = True
                        if window_len < window_len_target:
                            x_window, y_window, theta_window = [], [], []
                            window_len = 0
                            continue
                        
                if not trolley_flag:
                    (A_y, omega_y, psi_y, b_y), t_y = predictor.predict(np.array(y_window)), t
                    self.logger.info(f'trolley error: T:{2*np.pi/omega_y:.2f}, A:{A_y:.3f}, b:{b_y:.3f}')
                    if abs(b_y) > 0.020 and trolley_correction_count == 0:
                        while np.sign(A_y)*np.cos(omega_y * (t - t_y + 0.8) + psi_y) < 0:
                            t = time.perf_counter() - t0
                            time.sleep(0.01)
                        self.move_trolley(
                            v_max=0.017,
                            target=self.node.ros_msg_ctx.plc_info_msg.trolley_pos-b_y
                        )
                        self.move_trolley_pulse(0.01, 0.1)
                        trolley_correction_count += 1
                        x_window, y_window, theta_window = [], [], []
                        window_len = 0
                        continue
                    elif trolley_correction_count == 1:
                        trolley_flag = True
                    elif abs(b_y) <= 0.020:
                        trolley_flag = True

                # landing judgement
                if (gantry_flag and trolley_flag and angle_flag) and (not land_flag):
                    if -1/5 < np.sign(A_y)*np.sin(omega_y * (t - t_y + 3.0) + psi_y) < 0:
                        land_flag = True
                        self.logger.info('landing')

            # hoist velocity
            vel_ref = -0.20 if land_flag else 0.0
            
            if (vel_ref < 0) or angle_flag or (gantry_flag and np.rad2deg(abs(b_z)) < 0.2):
            # or (0.0<abs(x)<0.015 and 0.0<abs(y)<0.015 and 0.0<abs(np.rad2deg(theta))<0.15): 
                vel_cmd = HoistCmdEnum.DOWN.value  # 判断微调次数提前开制动器
            else:
                vel_cmd = HoistCmdEnum.STOP.value 

            set_hoist_velocity(source=self, value=vel_ref, command=vel_cmd)
            
            # cmd output
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.3f}, x:{x:.3f}, y:{y:.3f}, theta:{np.rad2deg(theta):.2f}, vel_cmd:{vel_cmd}')
            time.sleep(0.1)

    def stack_ctrl(self, object_height, repeat_limits):
        t0, t = time.perf_counter(), 0 
        start_height = self.node.ros_msg_ctx.plc_info_msg.hoist_height        
        trolley_flag, gantry_flag, angle_flag, land_flag = False, False, False, False
        gantry_correction_count, trolley_correction_count, angle_correction_count, retry_count = 0, 0, 0, 0
        x, y, theta, window_len, count, b_z = 0, 0, 0, 0, 0, 0
        x_window, y_window, theta_window = [], [], []
        window_len_target = 60
        predictor = SinePredictor(10)
        fitter = LineFitter(
            spreader_20_flag=self.node.ros_msg_ctx.plc_info_msg.spreader_20f,
            spreader_40_flag=self.node.ros_msg_ctx.plc_info_msg.spreader_40f,
            output_height=object_height+0.17
        )
        while True:
            t = time.perf_counter() - t0

            # exit condition
            if self.node.ros_msg_ctx.plc_info_msg.spreader_landed == True:
                self.logger.info("got land signal")
                stop_all(source=self)
                time.sleep(2) # 等待检测结果
                self.logger.info(f'stack land laser_state={self.node.ros_msg_ctx.stack_land_laser_msg.land_state} / vision_land_fault={self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault}')
                if self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault==0 and self.node.ros_msg_ctx.stack_land_laser_msg.land_state!=0:
                    Rtg_event_bus.send(RtgFeedBackEvent(source=self, msg_type=ApiMsgNameEnum.CT001, 
                        data=[CmdSet(cmd=CtrlCommandEnum.TWIST_LOCK.value, value=0)]))
                    self.logger.info('send twist unlock signal')
                    lock_count = 0
                    while not self.node.ros_msg_ctx.plc_info_msg.spreader_unlock:
                        if lock_count > 30:
                            raise RtgWorkFlowException('unlock unresponded', err_code=ExceptionCodeEnum.E117.value)
                        lock_count += 1
                        time.sleep(0.1)
                    self.logger.info('get stable twist unlock state')
                    self._refresh_land_row_pos()
                    return True
                elif ((self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault != 0) or (self.node.ros_msg_ctx.stack_land_laser_msg.land_state==0)) and retry_count < repeat_limits:
                    trolley_erro, left_div, right_div  = 0.0, 0.0, 0.0
                    gantry_erro, gantry_left, gantry_right = 0.0, 0.0, 0.0
                    if self.node.ros_msg_ctx.stack_land_laser_msg is not None:
                        for item in self.node.ros_msg_ctx.stack_land_laser_msg.laser_list:
                            trolley_map_sign = {
                                41: -1, # L7
                                42: -1, # L8
                                44: 1,  # L10
                                45: 1   # L11
                            }
                            gantry_map_sign = {
                                40: -1, # L6
                                43: 1 # L9
                            }
                            if item.device_id in trolley_map_sign.keys():
                                trolley_erro += item.distance * trolley_map_sign[item.device_id] * 0.5
                            if item.device_id in [41, 45]:
                                left_div += item.distance * trolley_map_sign[item.device_id]
                            if item.device_id in [42, 44]:
                                right_div += item.distance * trolley_map_sign[item.device_id]
                            # NOTE 大车方向数值可信度低 增加异常数值处理
                            if item.device_id in gantry_map_sign.keys() and (0.06 > item.distance > 0.02):
                                gantry_erro += item.distance * gantry_map_sign[item.device_id]

                        if abs(trolley_erro) > 0.2: # 
                            trolley_erro = 0.0 
                        # trolley_erro -= 0.04  
                    if trolley_erro == 0.0: # 如果2d激光判断没放偏但是进入放偏处理，主动往后移动留出视觉能准确识别的距离
                        trolley_erro = -0.06

                    self.logger.warning(f'repeat landing, laser_state={self.node.ros_msg_ctx.stack_land_laser_msg.land_state} / vision_land_fault={self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault}')
                    self.move_hoist(0.2, start_height)
                    time.sleep(2)
                    
                    if gantry_erro > 0.02:
                        self.move_gantry_pulse(0.15 if gantry_erro > 0 else -0.15, gantry_erro / 0.015)
                        self.logger.info(f"repeat landing, gantry move {gantry_erro}")

                    self.move_trolley(
                            v_max=0.017,
                            target=self.node.ros_msg_ctx.plc_info_msg.trolley_pos + trolley_erro
                        )
                    if abs(left_div-right_div) > 0.025: # TODO 计算数值反馈数值一直到位
                        self.spreader_action_pulse(2 if left_div > right_div else 1, .15)
                    
                    time.sleep(3)
                    retry_count += 1
                    Rtg_event_bus.send(RepeatLandFeedbackEvent(self, retry_count))
                    t0, t = time.perf_counter(), 0         
                    trolley_flag, gantry_flag, angle_flag, land_flag = False, False, False, False
                    gantry_correction_count, trolley_correction_count, angle_correction_count = 0, 0, 0
                    x, y, theta, window_len, count = 0, 0, 0, 0, 0
                    x_window, y_window, theta_window = [], [], []
                    window_len_target = 60
                    continue
                elif ((self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault != 0) or (self.node.ros_msg_ctx.stack_land_laser_msg.land_state==0)) and retry_count >= repeat_limits:
                    self.logger.info(f'ran out of retry chances, retry count: {retry_count}')
                    raise RtgWorkFlowException(f'stack land out of retry chances, laser_state={(self.node.ros_msg_ctx.stack_land_laser_msg.land_state==0)} / vision_land_fault={self.node.ros_msg_ctx.stack_land_vision_msg.vision_land_fault}', err_code=ExceptionCodeEnum.E117.value)
            if self.context.stop_flag:
                self.logger.info("got stop signal")
                stop_all(source=self)
                raise RtgWorkFlowStop('got stop flag', 'got stop flag')

            # get the perception result and maintain the mean value
            stack_land_pos = self.node.ros_msg_ctx.stack_land_vision_msg
            if stack_land_pos.corner_ru or stack_land_pos.corner_lu:
                x, y, theta = fitter.fit(
                    lu = stack_land_pos.corner_lu,
                    ld = stack_land_pos.corner_ld,
                    ru = stack_land_pos.corner_ru,
                    rd = stack_land_pos.corner_rd,
                )
            if window_len < window_len_target:
                    x_window.append(x)
                    y_window.append(y)
                    theta_window.append(theta)
                    window_len += 1

            # special conditions
            if t > 180:
                gantry_flag = True
                trolley_flag = True
                angle_flag = True
            if angle_correction_count >= 10 and abs(b_z) < .5:
                angle_flag = True
            if angle_correction_count >= 15 and abs(b_z) < 1:
                angle_flag = True
            if angle_correction_count >= 30 and abs(b_z) < 1.5:
                angle_flag = True
            if gantry_correction_count >= 8:
                gantry_flag = True
            if (not stack_land_pos.corner_ru) and (not stack_land_pos.corner_lu):
                count += 1
            else:
                count = 0

            # correction        
            if window_len == window_len_target:
                if not trolley_flag:
                    (A_x, omega_x, psi_x, b_x), t_x = predictor.predict(np.array(x_window)), t
                    self.logger.info(f'gantry error: T:{2*np.pi/omega_x:.2f}, A:{A_x:.3f}, b:{b_x:.3f}')
                    if abs(b_x) > 0.020 and gantry_flag == False:
                        gantry_correction_count += 1
                        self.move_gantry_pulse(0.1 if b_x>0 else -0.1, 1.2)
                        self.logger.info(f'gantry {"right" if b_x>0 else "left"}')
                        x_window, y_window, theta_window = [], [], []
                        window_len = 0
                        continue
                    else:
                        window_len_target = 30
                        gantry_flag = True

                if not trolley_flag:
                    (A_z, omega_z, psi_z, b_z), t_z = predictor.predict(np.array(theta_window)), t
                    self.logger.info(f'angle error: T:{2*np.pi/omega_z:.2f}, A:{np.rad2deg(A_z):.3f}, b:{np.rad2deg(b_z):.3f}')
                    if np.rad2deg(abs(b_z)) > .12 and angle_flag == False:
                        angle_correction_count += 1
                        while -0.2 < np.cos(omega_z * (t - t_z + 0.8) + psi_z) < 0.2:
                            t = time.perf_counter() - t0
                            time.sleep(0.01)
                        self.spreader_action_pulse(2 if b_z>0 else 1, .15)
                        # self.spreader_action(np.rad2deg(b_z))
                        # angle_flag = True
                        self.logger.info(f'spreader {"right" if b_z>0 else "left"}')
                        x_window, y_window, theta_window = [], [], []
                        window_len = 0
                        continue
                    else:
                        window_len_target = 60
                        angle_flag = True
                        if window_len < window_len_target:
                            x_window, y_window, theta_window = [], [], []
                            window_len = 0
                            continue
                        

                if not trolley_flag:
                    (A_y, omega_y, psi_y, b_y), t_y = predictor.predict(np.array(y_window)), t
                    self.logger.info(f'trolley error: T:{2*np.pi/omega_y:.2f}, A:{A_y:.3f}, b:{b_y:.3f}')
                    if abs(b_y) > 0.020 and trolley_correction_count == 0:
                        while np.sign(A_y)*np.cos(omega_y * (t - t_y + 0.8) + psi_y) < 0:
                            t = time.perf_counter() - t0
                            time.sleep(0.01)
                        self.move_trolley(
                            v_max=0.017,
                            target=self.node.ros_msg_ctx.plc_info_msg.trolley_pos-np.sign(b_y)*(abs(b_y)-0.00)
                        )
                        self.move_trolley_pulse(0.01, 0.1)
                        trolley_correction_count += 1
                        x_window, y_window, theta_window = [], [], []
                        window_len = 0
                        continue
                    elif trolley_correction_count == 1:
                        trolley_flag = True
                    elif abs(b_y) <= 0.020:
                        trolley_flag = True

                # landing judgement
                if (gantry_flag and trolley_flag and angle_flag) and (not land_flag):
                    if -1/5 < np.sign(A_y)*np.sin(omega_y * (t - t_y + 3.0) + psi_y) < 0:
                        land_flag = True
                        self.logger.info('landing')

            # hoist velocity
            vel_ref = -0.15 if land_flag else 0.0

            if (vel_ref < 0) or angle_flag or (gantry_flag and np.rad2deg(abs(b_z)) < 0.2):
            # or (0.0<abs(x)<0.015 and 0.0<abs(y)<0.015 and 0.0<abs(np.rad2deg(theta))<0.15): 
                vel_cmd = HoistCmdEnum.DOWN.value  # 判断微调次数提前开制动器
            else:
                vel_cmd = HoistCmdEnum.STOP.value 

            set_hoist_velocity(source=self, value=vel_ref, command=vel_cmd)

            # cmd output
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.2f}, x:{x:.3f}, y:{y:.3f}, theta:{np.rad2deg(theta):.2f}, vel_cmd:{vel_cmd}')

            # control cycle
            time.sleep(0.1)

    def _refresh_land_row_pos(self, ):
        """ 堆场放箱更新数值 
            成功放好且和标准数值在相对准确范围内
        """
        plc_info = self.node.ros_msg_ctx.plc_info_msg
        if plc_info is None:
            return 
        fitter_trolley_pos = plc_info.trolley_pos-0.001*(900-0.5*(plc_info.agss1+plc_info.agss2))
        for row_index in [1, 2, 3, 4, 5, 6]:
            if abs(self.context.last_row_pos[row_index] - fitter_trolley_pos) < 0.1 \
                and (self.context.standard_row_pos[row_index] - fitter_trolley_pos) < 0.1:
                self.context.last_row_pos[row_index] = fitter_trolley_pos
                self.logger.warning(f"renew row-{row_index}, last_trolley_pos={fitter_trolley_pos},")
                return 

    def load_ctrl(self, target):
        t0, t = time.perf_counter(), 0 
        freq_ctr = FreqController(0.15)
        trolley_flag = False
        gantry_correction_count, trolley_correction_count = 0, 0
        while True:
            t = time.perf_counter() - t0

            # exit conditions
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowStop('got stop signal') 
            if self.node.ros_msg_ctx.plc_info_msg.spreader_landed == True: # type: ignore
                self.logger.info("got land signal")
                stop_all(source=self)
                time.sleep(1) # 着箱后等待1s再开锁
                Rtg_event_bus.send(RtgFeedBackEvent(source=self, msg_type=ApiMsgNameEnum.CT001, 
                    data=[CmdSet(cmd=CtrlCommandEnum.TWIST_LOCK.value, value=0)]))
                self.logger.info('send twist unlock signal')
                lock_count = 0
                while not  self.node.ros_msg_ctx.plc_info_msg.spreader_unlock:
                    if lock_count > 30:
                        raise RtgWorkFlowException('unlock unresponded', err_code=ExceptionCodeEnum.E117.value)
                    lock_count += 1
                    time.sleep(0.1)
                self.logger.info('get stable twist unlock state')
                return True
            if t > 45:
                stop_all(source=self)
                self.logger.info('load timeout')
                raise RtgWorkFlowException('task timeouts', err_code=ExceptionCodeEnum.E117.value)  
            if gantry_correction_count >= 2 or trolley_correction_count >= 5:
                stop_all(source=self)
                raise RtgWorkFlowException('load failed!', err_code=ExceptionCodeEnum.E117.value)


            # trolley minor correction
            if abs(self.node.ros_msg_ctx.plc_info_msg.trolley_pos-self.node.ros_msg_ctx.truck_land_pos_msg.land_x) > 0.03 and (not trolley_flag) and trolley_correction_count < 2: # type: ignore
                trolley_correction_count += 1
                if self.node.ros_msg_ctx.plc_info_msg.trolley_pos < self.node.ros_msg_ctx.truck_land_pos_msg.land_x:# type: ignore
                    self.logger.info('trolley forward correction')
                    self.move_trolley_pulse(0.1, 0.8)
                    time.sleep(1)
                else:
                    self.logger.info('trolley backward correction')
                    self.move_trolley_pulse(-0.1, 0.8)
                    time.sleep(1)
            else:
                trolley_flag = True

            # hoist velocity
            vel_ref = -0.12 if trolley_flag else 0.0
            if vel_ref < 0:
                vel_cmd = HoistCmdEnum.DOWN.value 
            else:
                vel_cmd = HoistCmdEnum.STOP.value 
            set_hoist_velocity(source=self, value=vel_ref, command=vel_cmd)

            # cmd output
            if DEBUG_FLAG:
                self.logger.info(f't:{t:.2f}, x:{self.node.ros_msg_ctx.plc_info_msg.trolley_pos-self.node.ros_msg_ctx.truck_land_pos_msg.land_x:.2f}, y:{self.node.ros_msg_ctx.truck_land_pos_msg.land_y}, height:{self.node.ros_msg_ctx.plc_info_msg.hoist_height:.2f}, ') # type: ignore
            freq_ctr.update()

    def adjust_spreader(self, size: SpreaderSizeEnum, asyn: bool):
        spreader_size_cnt = 0
        match size:
            case SpreaderSizeEnum.SIZE_20:
                key = "spreader_20f"
            case SpreaderSizeEnum.SIZE_40:
                key = "spreader_40f"
            case SpreaderSizeEnum.SIZE_45:
                key = "spreader_45f"
            case _:
                raise ValueError(f"Invalid spreader size: {size}")
        
        # TODO 线程并行处理
        if asyn == True:
            if key == 'spreader_20f':
                value = 1
            elif key == 'spreader_40f':
                value = 2
            elif key == 'spreader_45f':
                value = 3
            else:
                raise RtgWorkFlowStop('illegal spreader size')
            Rtg_event_bus.send(RtgFeedBackEvent(source=self, msg_type=ApiMsgNameEnum.CT001, 
                               data=[CmdSet(cmd=CtrlCommandEnum.SPREADER_SIZE.value, value=value)]))
        else:
            while getattr(self.node.ros_msg_ctx.plc_info_msg, key) != True:
                if self.context.stop_flag:
                    stop_all(source=self)
                    self.logger.info("got stop signal")
                    break
                if key == 'spreader_20f':
                    value = 1
                elif key == 'spreader_40f':
                    value = 2
                elif key == 'spreader_45f':
                    value = 3
                else:
                    raise RtgWorkFlowException('illegal spreader size')
                Rtg_event_bus.send(RtgFeedBackEvent(source=self, msg_type=ApiMsgNameEnum.CT001, 
                                data=[CmdSet(cmd=CtrlCommandEnum.SPREADER_SIZE.value, value=value)]))
                time.sleep(0.1)
                spreader_size_cnt += 1
                if spreader_size_cnt > self.spreader_size_count_max:
                    raise ValueError(f"spreader size {key} adjust failed")

    def flipper_left(self, value):
        count = 0
        freq_ctr = FreqController(0.05)
        if self.node.ros_msg_ctx.plc_info_msg.flipper_left_down != value:
            Rtg_event_bus.send(RtgFeedBackEvent(source=self, msg_type=ApiMsgNameEnum.CT001, 
            data=[CmdSet(cmd=CtrlCommandEnum.FLIPPER_MULTI.value, value=int(0b1010))]))
            while self.node.ros_msg_ctx.plc_info_msg.flipper_left_down != value:
                count += 1
                if count > 100:
                    raise RtgWorkFlowException('left flipper unresponed', err_code=ExceptionCodeEnum.E117.value)
                freq_ctr.update()
        else:
            return

    def flipper_right(self, value):
        count = 0
        freq_ctr = FreqController(0.05)
        if self.node.ros_msg_ctx.plc_info_msg.flipper_right_down != value:
            Rtg_event_bus.send(RtgFeedBackEvent(source=self, msg_type=ApiMsgNameEnum.CT001, 
            data=[CmdSet(cmd=CtrlCommandEnum.FLIPPER_MULTI.value, value=int(0b0101))]))
            time.sleep(3)
            while self.node.ros_msg_ctx.plc_info_msg.flipper_right_down != value:
                count += 1
                if count > 100:
                    raise RtgWorkFlowException('right flipper unresponed', err_code=ExceptionCodeEnum.E117.value)
                freq_ctr.update()
        else:
            return
        
    def _wait_permit(self, key: str):
        ''' 等待1s是否有permit '''
        for _ in range(10):
            plc_info = self.node.ros_msg_ctx.plc_info_msg
            if (plc_info is None):
                return False
            map_permit = {
                "hoist_run_permit_down": plc_info.hoist_run_permit_down,
                "hoist_run_permit_up": plc_info.hoist_run_permit_up,
                "trolley_run_permit_backward": plc_info.trolley_run_permit_backward,
                "trolley_run_permit_forward": plc_info.trolley_run_permit_forward,
                "gantry_run_permit_left": plc_info.gantry_run_permit_left,
                "gantry_run_permit_right": plc_info.gantry_run_permit_right,                
            }
            if key not in map_permit.keys():
                return False
            if map_permit.get(key):
                return True
            if (key == "hoist_run_permit_up") and (plc_info.hoist_height > self.context.hoist_top_stop_height):
                return True
            time.sleep(0.1)
        
        return False    

    def spreader_home(self):
        Rtg_event_bus.send(RtgFeedBackEvent(source=self, msg_type=ApiMsgNameEnum.CT001, 
            data=[CmdSet(cmd=CtrlCommandEnum.SPREADER_HOME.value, value=1)]))
        count = 0
        while not self.node.ros_msg_ctx.plc_info_msg.spreader_home:
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                return False
            if count > 5:
                self.logger.info('spreader home unresponded')
                break
            count += 1
            time.sleep(1)

    def spreader_zero(self):
        count = 0
        if self.node.ros_msg_ctx.spreader_pos_msg is None:
            return # TODO raise erro
        zeta = zeta_init = np.rad2deg(self.node.ros_msg_ctx.spreader_pos_msg.spreader_zeta)
        freq_ctr = FreqController(0.3)
        if abs(zeta) < 0.2:
            return 
        while abs(zeta) > 0.15 and zeta*zeta_init>0:
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowException('get stop signal')
            if count > 150:
                stop_all(source=self)
                self.logger.info('spreader zero failed')
                raise RtgWorkFlowException('spreader zero failed', err_code=ExceptionCodeEnum.E117.value)
            self.spreader_action_pulse(1 if zeta > 0 else 2, 0.1)
            freq_ctr.update()
            if DEBUG_FLAG:
                self.logger.info(f"count:{count}; zeta: {zeta:.3f}")
            zeta = np.rad2deg(self.node.ros_msg_ctx.spreader_pos_msg.spreader_zeta)
            count += 1

    def spreader_zero_encoder(self, ):
        '''
            比中位小时需要需要右旋调整 / 
        '''
        count = 0
        if self.node.ros_msg_ctx.plc_info_msg is None:
            return # TODO raise erro
        
        gantry_angle = 0.0
        if self.node.ros_msg_ctx.gantry_pos_msg is not None:
            gantry_angle = np.rad2deg(self.node.ros_msg_ctx.gantry_pos_msg.gantry_angle)
        skew_zero_pos = self.context.skew_zero_pos + (gantry_angle / 5.0 * 175)
        skew_pos = skew_pos_init = self.node.ros_msg_ctx.plc_info_msg.skew_pos
        direction = 1 if (skew_pos-skew_zero_pos) > 0 else 2
        freq_ctr = FreqController(0.05)
        if abs(skew_zero_pos - skew_pos) < 5:
            return 
        while abs(skew_zero_pos - skew_pos) > 5 and (skew_pos-skew_zero_pos)*(skew_pos_init-skew_zero_pos)>0:
            if self.context.stop_flag:
                stop_all(source=self)
                self.logger.info("got stop signal")
                raise RtgWorkFlowException('get stop signal')
            if count > 400:
                stop_all(source=self)
                self.logger.info('spreader zero failed')
                raise RtgWorkFlowException('spreader zero failed', err_code=ExceptionCodeEnum.E117.value)

            start_spreader_action(source=self, direction=direction)

            freq_ctr.update()
            if DEBUG_FLAG:
                self.logger.info(f"count:{count}; skew_pos: {skew_pos:.3f}; skew_pos_init: {skew_pos_init:.3f}")
            skew_pos = self.node.ros_msg_ctx.plc_info_msg.skew_pos
            count += 1

        stop_spreader_action(source=self, direction=direction)

    def reset_gantry_encoder(self):
        reset_plc_gantry_pos(source=self)
        freq_ctr = FreqController(0.05)
        count = 0
        while count < 100:
            if abs(self.node.ros_msg_ctx.plc_info_msg.gantry_pos) < 0.001:
                return 
            count += 1
            freq_ctr.update()
        raise RtgWorkFlowException('gantry encoder zeroing failed')

    def auto_steering_step(self):
        if self.node.ros_msg_ctx.plc_info_msg is None:
            return 
        control_param = PIDParameters(kp=0.015, ki=0, kd=0, lower=-0.1, upper=0.1)
        controller = PIDController(control_param)            
        agss1, agss2, = self.node.ros_msg_ctx.plc_info_msg.agss1, self.node.ros_msg_ctx.plc_info_msg.agss2
        # agss1, agss2 = self.node.ros_msg_ctx.gantry_pos_msg.visi1n_deviation2, self.node.ros_msg_ctx.gantry_pos_msg.vision_deviation2
        yaw = agss1 - agss2
        agss_avg = agss1/2. + agss2/2.

        # 大车减速逻辑，手柄左负右正
        v_left_max, v_right_max = -1.4, 1.4
        v_left_limit, v_right_limit = 1.0, 1.0
        # region 防撞减速
        if self.node.gantry_left_slow:
            v_left_limit = 0.30
        if self.node.gantry_right_slow:
            v_right_limit = 0.3
        if self.node.gantry_left_stop:
            v_left_limit = 0.0
            if self.node.ros_msg_ctx.plc_info_msg.bypass_ls_fb and self.node.ros_msg_ctx.plc_info_msg.general_bypass_fb:
                v_left_limit = 0.2
        if self.node.gantry_right_stop:
            v_right_limit = 0.0
            if self.node.ros_msg_ctx.plc_info_msg.bypass_ls_fb and self.node.ros_msg_ctx.plc_info_msg.general_bypass_fb:
                v_right_limit = 0.2
        # end region

        # region 速度判断
        # 左负右正
        v_joystick_gantry_fb = self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb
        v_gantry = 0.25 * (
            self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_1 + \
            self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_2 + \
            self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_3 + \
            self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_4
        )
        # end region

        # region 大车位置校验
        gantry_pos_msg = self.node.ros_msg_ctx.gantry_pos_msg 
        if gantry_pos_msg is not None:               
            block_no, pos_range = self.context.work_area.blocks, sorted(self.context.work_area.work_area)
            # if ("default" not in block_no) and (gantry_pos_msg.block not in block_no):
            if self.node.ros_msg_ctx.plc_info_msg.bypass_ls_fb and self.node.ros_msg_ctx.plc_info_msg.general_bypass_fb:
                v_left_limit, v_right_limit = 0.2, 0.2 
            elif (gantry_pos_msg.gantry_pos < pos_range[0]) or (gantry_pos_msg.gantry_pos > pos_range[1]):
                v_left_limit, v_right_limit = 0.0, 0.0
                self.logger.warning(f"v_left_limit={v_left_limit}|v_right_limit={v_right_limit}|block={gantry_pos_msg.block}|block_area={block_no}|gantry_pos={gantry_pos_msg.gantry_pos}|pos_range={pos_range}", err_code=ExceptionCodeEnum.E105.value)        
            elif (gantry_pos_msg.gantry_pos < pos_range[0]+5.0) or (gantry_pos_msg.gantry_pos > pos_range[1]-5.0):
                if (gantry_pos_msg.gantry_pos < pos_range[0]+5.0) and (v_joystick_gantry_fb > 0 or v_gantry > 0):
                    v_right_limit = 0.0
                    self.logger.warning(f"v_gantry={v_gantry}|v_joystick_gantry_fb={v_joystick_gantry_fb}|v_left_limit={v_left_limit}|v_right_limit={v_right_limit}|block={gantry_pos_msg.block}|block_area={block_no}|gantry_pos={gantry_pos_msg.gantry_pos}|pos_range={pos_range}", err_code=ExceptionCodeEnum.E105.value)
                if (gantry_pos_msg.gantry_pos > pos_range[1]-5.0) and (v_joystick_gantry_fb < 0 or v_gantry < 0):
                    v_left_limit = 0.0        
                    self.logger.warning(f"v_gantry={v_gantry}|v_joystick_gantry_fb={v_joystick_gantry_fb}|v_left_limit={v_left_limit}|v_right_limit={v_right_limit}|block={gantry_pos_msg.block}|block_area={block_no}|gantry_pos={gantry_pos_msg.gantry_pos}|pos_range={pos_range}", err_code=ExceptionCodeEnum.E105.value)
            elif (gantry_pos_msg.gantry_pos < pos_range[0]+16.0) or (gantry_pos_msg.gantry_pos > pos_range[1]-16.0):
                if (gantry_pos_msg.gantry_pos < pos_range[0]+16.0) and (v_joystick_gantry_fb > 0 or v_gantry > 0):
                    v_right_limit = 0.3
                if (gantry_pos_msg.gantry_pos > pos_range[1]-16.0) and (v_joystick_gantry_fb < 0 or v_gantry < 0):
                    v_left_limit = 0.3
                # self.logger.warning(f"v_left_limit={v_left_limit}|v_right_limit={v_right_limit}|block={gantry_pos_msg.block}|block_area={block_no}|gantry_pos={gantry_pos_msg.gantry_pos}|pos_range={pos_range}", err_code=ExceptionCodeEnum.E105.value)        
        # end region
                 
        # region 大车左停止 / 大车右停止
        if not self.node.ros_msg_ctx.plc_info_msg.gantry_run_permit_right:
            v_right_limit = 0.0
            if self.node.ros_msg_ctx.plc_info_msg.bypass_ls_fb and self.node.ros_msg_ctx.plc_info_msg.general_bypass_fb:
                v_right_limit = 0.2
        if not self.node.ros_msg_ctx.plc_info_msg.gantry_run_permit_left:
            v_left_limit = 0.0
            if self.node.ros_msg_ctx.plc_info_msg.bypass_ls_fb and self.node.ros_msg_ctx.plc_info_msg.general_bypass_fb:
                v_left_limit = 0.2
        # end region 

        # region plc 大车限速
        # 限位旁路，大车限速20%
        if self.node.ros_msg_ctx.plc_info_msg.bypass_ls_fb:
            v_left_limit = min(v_left_limit, 0.2)
            v_right_limit = min(v_right_limit, 0.2)
        # 吊具闭锁，大车限速50%
        if self.node.ros_msg_ctx.plc_info_msg.spreader_lock:
            v_left_limit = min(v_left_limit, 0.5)
            v_right_limit = min(v_right_limit, 0.5)
        # agss过近左限速
        if self.node.ros_msg_ctx.plc_info_msg.agss_left_gsd:
            v_left_limit = min(v_left_limit, 0.2)
        # agss过近右限速
        if self.node.ros_msg_ctx.plc_info_msg.agss_right_gsd:
            v_right_limit = min(v_right_limit, 0.2)
        # 取电小车边缘限速
        if self.node.ros_msg_ctx.plc_info_msg.aptt_gsd:
            v_left_limit = min(v_left_limit, 0.1)
            v_right_limit = min(v_right_limit, 0.1)
        # 通用旁路，大车限速20%
        if self.node.ros_msg_ctx.plc_info_msg.general_bypass_fb:
            v_left_limit = min(v_left_limit, 0.2)
            v_right_limit = min(v_right_limit, 0.2)
        # 远控设置限速20%
        if self.node.ros_msg_ctx.plc_info_msg.speed_limit:
            v_left_limit = min(v_left_limit, 0.2)
            v_right_limit = min(v_right_limit, 0.2)
        # 吊具不在上停止位置/小车不在车道，大车限速10%
        if self.node.ros_msg_ctx.plc_info_msg.spreader_not_top_limit:
            v_left_limit = min(v_left_limit, 0.1)
            v_right_limit = min(v_right_limit, 0.1)
        # end region

        # forward/backward velocity from joystick 
        v = max(min(self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb/255.0*1.5, v_right_max*v_right_limit), v_left_max*v_left_limit)

        if self.context.auto_steering_flag:     
            v = 0.9 * v # 开启辅助纠偏，预留10%速度分配给纠偏
            if abs(v - self.last_joystick_gantry_velocity) > 0.05 * 0.20:
                if v > self.last_joystick_gantry_velocity:
                    v = self.last_joystick_gantry_velocity + 0.05 * 0.20
                else:
                    v = self.last_joystick_gantry_velocity - 0.05 * 0.20        

            # yawwing correction
            yaw_target = 0
            if agss_avg < 875 and v < 0:
                yaw_target = 80
            elif agss_avg > 925 and v < 0:
                yaw_target = -80
            if agss_avg < 875 and v > 0:
                yaw_target = -80
            elif agss_avg > 925 and v > 0:
                yaw_target = 80
            correction = controller.calculate_output(yaw_target, yaw)

            # velocity limits
            if abs(v) < 0.005:
                v = 0.0

            # correction limits
            if abs(correction) > abs(v):
                correction = abs(v) if correction > 0 else -abs(v)

            # send control cmd
            vl, vr = v-correction, v+correction
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or (abs(self.last_joystick_gantry_velocity)):
                set_gantry_velocity(source=self, vl=vl, vr=vr)
                if DEBUG_FLAG:
                    self.logger.info(f'vr:{vr:.3f}, vl:{vl:.3f}, v_right_limit:{v_right_limit:.2f}, v_left_limit:{v_left_limit:.2f}, yaw:{yaw}, vl_fb:{self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_1:.3f}, vr_fb:{self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_3:.3f}')                   
        elif (
            self.node.ros_msg_ctx.plc_info_msg.ctrl_mode_manual and 
            self.node.ros_msg_ctx.plc_info_msg.ctrl_mode_remote and 
            (not self.node.ros_msg_ctx.plc_info_msg.gantry_move_assist)
        ): # 远控手动非纠偏状态下的速度转发
            if self.node.ros_msg_ctx.plc_info_msg.joystick_gantry_fb or (abs(self.last_joystick_gantry_velocity)):
                vl, vr = v, v
                set_gantry_velocity(source=self, vl=vl, vr=vr)
                if DEBUG_FLAG:
                    self.logger.info(f'vr:{vr:.3f}, vl:{vl:.3f}, v_right_limit:{v_right_limit:.2f}, v_left_limit:{v_left_limit:.2f}, yaw:{yaw}, vl_fb:{self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_1:.3f}, vr_fb:{self.node.ros_msg_ctx.plc_info_msg.gantry_velocity_3:.3f}')                   

        self.last_joystick_gantry_velocity = v