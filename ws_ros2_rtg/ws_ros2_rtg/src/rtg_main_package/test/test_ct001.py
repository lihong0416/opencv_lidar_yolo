import math
import random
import os
import traceback
from rtg_common_package.base.zmq_api_base import (
    ZmqApiNodeBase,
    ZmqApiNodeBaseWithHeartbeat,
)
from rtg_common_package.data_objects.enums.api_enum import ApiMsgNameEnum
from rtg_common_package.data_objects.enums.rtg_enum import (
    SpreaderActionEnum,
    CtrlCommandEnum,
    SpreaderSizeEnum,
    WorkStateEnum,
)
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.subscription import Subscription
from rtg_algorithm_interfaces.msg import SpreaderPosMsg, GantryPosMsg, SaftyDetectMsg, StackLandDetMsg
from rtg_common_package import plc_utils
from rtg_common_package.data_objects.api_msg import (PlcRtgStatus, SpreaderPositionStatus, ObjectInfo,
                                                     GantryPositionData, SafetyDetectionResult, AutoAlignment)
from rtg_dao_package.entity import PlcConfig
from rtg_dao_package.entity_manager import PlcDao
from sensor_device_interfaces.msg._plc_msg import PlcMsg
import time
import numpy as np


# from rtg_common_package.loggers.db_logger import Api_msg_recorder, Db_handler
from rtg_common_package.service.api_msg_service import ZmqTask
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from rtg_dao_package.entity import ApiConfig
from rtg_common_package.data_objects.api_msg import (
    ApiMsg,
    CmdSet,
    ControlModuleStatus,
    PlcRtgStatus,
)

class TimeoutException(Exception):
    def __init__(self, msg: str):
        super().__init__(msg)

class OutOfRangeException(Exception):
    def __init__(self, msg: str):
        super().__init__(msg)

class ViApiTester(ZmqApiNodeBaseWithHeartbeat):
    def __init__(self):
        api_config = ApiConfig()
        api_config.sender_name = "VI"
        api_config.crane_id = "TT652"
        api_config.default_receiver = "MC"
        api_config.zmq_boardcast_pub_url = "tcp://127.0.0.1:9000"
        api_config.zmq_bind_url = "tcp://127.0.0.1:9004"
        api_config.name = "CT001_TEST_VI_NODE"
        api_config.debug = True      
        super().__init__(api_config, Node(api_config.name))
                
class WorkModeTester(ZmqApiNodeBaseWithHeartbeat):
    def __init__(self):
        self.data_records = {}  # 存储测试数据
        api_config = ApiConfig()
        api_config.sender_name = "CT"
        api_config.crane_id = "TT652"
        api_config.default_receiver = "MC"
        api_config.zmq_boardcast_pub_url = "tcp://127.0.0.1:9001"
        api_config.zmq_bind_url = "tcp://127.0.0.1:9004"
        api_config.name = "MC116_RECEIVER_NODE"
        api_config.debug = True
        self.auto_alignment_info: AutoAlignment | None = None
        super().__init__(api_config, Node(api_config.name))
    
    @ZmqTask(ApiMsgNameEnum.MC116)
    def update_plc_info(self, msg: ApiMsg[AutoAlignment]):
        self.auto_alignment_info = msg.data  
        # print(msg)
        
class ControlInterfaceTester(ZmqApiNodeBaseWithHeartbeat):
    def __init__(self):
        """
        初始化测试控制器
        :param default_receiver: 默认消息接收方标识
        """
        self.data_records = {}  # 存储测试数据
        api_config = ApiConfig()
        api_config.sender_name = "CT"
        api_config.crane_id = "TT652"
        api_config.default_receiver = "MC"
        api_config.zmq_boardcast_pub_url = "tcp://127.0.0.1:9000"
        api_config.zmq_bind_url = "tcp://127.0.0.1:9002"
        api_config.name = "CT001_TEST_NODE"
        api_config.debug = True
        self.plc_info: PlcRtgStatus | None = None
        super().__init__(api_config, Node(api_config.name))
        # self._init_gantry_info_subscription()
        self._init_spreader_info_subscription()
        # self._init_stack_land_info_subscription()
    
    def _init_gantry_info_subscription(self):
        cb_group = MutuallyExclusiveCallbackGroup()
        # self.recevie_gantry_info_time = time.time()
        self.gantry_postion_subscriber = self.ros2_node.create_subscription(
            msg_type=GantryPosMsg, 
            topic="/GantryPosMsg", 
            callback=self._gantry_info_callback,
            qos_profile=10, 
            callback_group=cb_group
        )   
        self.gantry_pos = -1e10
        self.gantry_angle = -1e10
        self.gantry_deviation = -1e10
    
    def _gantry_info_callback(self, msg):
        # t = time.time()
        # print('delta t:', t-self.recevie_gantry_info_time)
        # self.recevie_gantry_info_time = t
        self.gantry_pos = msg.gantry_pos
        self.gantry_angle = msg.gantry_angle
        self.gantry_deviation = msg.gantry_deviation

    def _init_spreader_info_subscription(self):
        cb_group = MutuallyExclusiveCallbackGroup()
        self.spreader_info_subscriber = self.ros2_node.create_subscription(
            msg_type=SpreaderPosMsg, 
            topic="/SpreaderPosMsg", 
            callback=self._spreader_info_callback,
            qos_profile=10, 
            callback_group=cb_group
        )   
        self.spreader_zeta = 1e10
        self.spreader_theta = 1e10
         
    def _spreader_info_callback(self, msg:SpreaderPosMsg):
        self.spreader_zeta = msg.spreader_zeta
        self.spreader_theta = msg.spreader_theta
        # t = time.time()
        # print('delta t2:', t-self.receive_spreader_info_time)
        # self.receive_spreader_info_time = t
        
    def _init_stack_land_info_subscription(self):
        cb_group = MutuallyExclusiveCallbackGroup()
        self.spreader_info_subscriber = self.ros2_node.create_subscription(
            msg_type=StackLandDetMsg, 
            topic="/StackLandDetMsg", 
            callback=self._stack_land_info_callback,
            qos_profile=10, 
            callback_group=cb_group
        )   
        self.corner_ld = None
        self.corner_lu = None
        self.corner_rd = None
        self.corner_ru = None
        self.line_ld = None
        self.line_lu = None
        self.line_rd = None
        self.line_ru = None
         
    def _stack_land_info_callback(self, msg:StackLandDetMsg):
        if msg.corner_ld:
            self.corner_ld = msg.corner_ld
            self.corner_lu = msg.corner_lu
            self.corner_rd = msg.corner_rd
            self.corner_ru = msg.corner_ru
        if msg.line_ld:
            try:
                self.line_ld = np.array([msg.line_ld[0], msg.line_ld[1]]) 
                self.line_lu = np.array([msg.line_lu[0], msg.line_lu[1]])
                self.line_rd = np.array([msg.line_rd[0], msg.line_rd[1]])
                self.line_ru = np.array([msg.line_ru[0], msg.line_ru[1]])
            except:
                pass
        
    
    @ZmqTask(ApiMsgNameEnum.MC001)
    def update_plc_info(self, msg: ApiMsg[PlcRtgStatus]):
        self.plc_info = msg.data
        
        # print(msg)

    def send_normal_mode(self):
        """
        ct_004:
        """

        data = ControlModuleStatus(
            spreader_move_mode=0,
            work_state=WorkStateEnum.NORMAL.value,
            block="",
            gantry_move_supervise_mode=0,
            otk_operation_mode=0,
            itk_operation_mode=0,
            is_running_action=False,
            is_running_auto_alignment=False,
            alignment_type=0,
            alignment_state=0,
            is_running_auto_steering=False,
        )
        wait_send_msg = self.create_send_msg(
            msg_name=ApiMsgNameEnum.CT004, receiver=self.default_receiver, data=data
        )

        self.send_msg(wait_send_msg)
        self.msg_cache.set_ct_msg(wait_send_msg)

    def send_debug_mode(self):
        """
        ct_004:
        """

        data = ControlModuleStatus(
            spreader_move_mode=0,
            work_state=WorkStateEnum.DEBUG.value,
            block="",
            gantry_move_supervise_mode=0,
            otk_operation_mode=0,
            itk_operation_mode=0,
            is_running_action=False,
            is_running_auto_alignment=False,
            alignment_type=0,
            alignment_state=0,
            is_running_auto_steering=False,
        )
        wait_send_msg = self.create_send_msg(
            msg_name=ApiMsgNameEnum.CT004, receiver=self.default_receiver, data=data
        )

        self.send_msg(wait_send_msg)
        self.msg_cache.set_ct_msg(wait_send_msg)

    def send_auto_steering(self):
        """
        ct_004:
        """

        data = ControlModuleStatus(
            spreader_move_mode=0,
            work_state=WorkStateEnum.DEBUG.value,
            block="",
            gantry_move_supervise_mode=0,
            otk_operation_mode=0,
            itk_operation_mode=0,
            is_running_action=False,
            is_running_auto_alignment=False,
            alignment_type=0,
            alignment_state=0,
            is_running_auto_steering=True,
        )
        wait_send_msg = self.create_send_msg(
            msg_name=ApiMsgNameEnum.CT004, receiver=self.default_receiver, data=data
        )

        self.send_msg(wait_send_msg)
        self.msg_cache.set_ct_msg(wait_send_msg)

    def send_auto_alignment(self, type, state):
        """
        ct_004:
        """

        data = ControlModuleStatus(
            spreader_move_mode=0,
            work_state=WorkStateEnum.DEBUG.value,
            block="",
            gantry_move_supervise_mode=0,
            otk_operation_mode=0,
            itk_operation_mode=0,
            is_running_action=False,
            is_running_auto_alignment=True,
            alignment_type=type,
            alignment_state=state,
            is_running_auto_steering=False,
        )
        wait_send_msg = self.create_send_msg(
            msg_name=ApiMsgNameEnum.CT004, receiver=self.default_receiver, data=data
        )

        self.send_msg(wait_send_msg)
        self.msg_cache.set_ct_msg(wait_send_msg)

    def create_gantry_stop_cmd(self):
        return [
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_1.value, value=0.0),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_2.value, value=0.0),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_3.value, value=0.0),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_4.value, value=0.0),
        ]

    def create_hoist_stop_cmd(self):
        return [
            CmdSet(cmd=CtrlCommandEnum.HOIST_VEL.value, value=0.0),
        ]

    def create_trolley_stop_cmd(self):
        return [CmdSet(cmd=CtrlCommandEnum.TROLLEY_VEL.value, value=0.0)]

    def create_gantry_single_step_test_cmd(self, speed: float = 0.3, negative: bool = False):
        value = -speed if negative else speed
        return [
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_1.value, value=value),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_2.value, value=value),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_3.value, value=value),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_4.value, value=value),
        ]

    def create_trolley_single_step_test_cmd(self, speed: float = 0.1, negative: bool = False):
        value = -speed if negative else speed
        return [CmdSet(cmd=CtrlCommandEnum.TROLLEY_VEL.value, value=value)]

    def create_hoist_single_step_test_cmd(self, speed: float = 0.1, negative: bool = False):
        value = -speed if negative else speed
        return [CmdSet(cmd=CtrlCommandEnum.HOIST_VEL.value, value=value)]

    def send_ctrl_command(self, cmd_list: list[CmdSet]):
        """
        发送控制指令的统一接口
        """
        # 创建并发送控制消息

        wait_send_msg = self.create_send_msg(
            ApiMsgNameEnum.CT001, self.default_receiver, cmd_list
        )
        # print(f"[SEND] 发送控制指令: {wait_send_msg}")
        # 实际发送逻辑:
        self.send_msg(wait_send_msg)
        self.msg_cache.set_ct_msg(wait_send_msg)

    def record_data(self, test_name, data):
        """
        记录测试数据
        :param test_name: 测试名称
        :param data: 要记录的数据
        """
        if test_name not in self.data_records:
            self.data_records[test_name] = []
        self.data_records[test_name].append(data)

    def save_data(self, test_name, save_dir):
        """
        保存测试数据到文件
        :param test_name: 测试名称
        """
        if test_name in self.data_records:
            filename = f"{test_name}"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            # with open(os.path.join(save_dir, filename), "w") as f:
            #     print(self.data_records[test_name])
            #     f.write(self.data_records[test_name])
            np.save(os.path.join(save_dir, filename), np.vstack(self.data_records[test_name]))
            print(f"[SAVE] 已保存测试数据到 {filename}")

    def emergency_stop(self):
        """紧急停止所有设备"""
        print("===== 执行紧急停止 =====")
        cmd_list = [
            CmdSet(cmd=CtrlCommandEnum.HOIST_VEL.value, value=0.0),
            CmdSet(cmd=CtrlCommandEnum.TROLLEY_VEL.value, value=0.0),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_1.value, value=0.0),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_2.value, value=0.0),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_3.value, value=0.0),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_4.value, value=0.0),
        ]
        self.send_ctrl_command(cmd_list)
        print("所有设备已停止")


import threading
import rclpy

before_send_ct004_sleep_time = 3
after_send_ct004_sleep_time = 3
hoist_test_vel = 0.1
trolley_test_vel = 0.1
gantry_test_vel = 0.06
gantry_run_time = 10
trolley_run_time = 8
hoist_run_time = 20
lock = threading.Lock()

def init_and_start_control_interface_tester(args=None):

    # from rclpy import node
    rclpy.init(args=args)
    # 初始化测试控制器
    tester = ControlInterfaceTester()
    # vi_tester = ViApiTester()
    test_thread = threading.Thread(target=tester.start)
    # vi_test_thread = threading.Thread(target=vi_tester.start)
    # vi_test_thread.start()
    test_thread.start()
    return tester, test_thread

def init_and_start_MC116_receiver():
    tester = WorkModeTester()
    test_thread = threading.Thread(target=tester.start)
    test_thread.start()
    return tester, test_thread

# ====== 测试基础连接 ======
def test_base_connect():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)
        assert tester.plc_info is not None
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()

# ====== 测试急停 ======
def test_emergency_stop():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)
        assert tester.plc_info is not None
        tester.emergency_stop()
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()

# ====== 测试大车单步运行 ======
def test_gantry_single_step_move():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_gantry_single_step_test_cmd(speed=gantry_test_vel)
        stop_cmd = tester.create_gantry_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        start_time = time.time()
        while time.time() - start_time <= gantry_run_time:
            tester.send_ctrl_command(ctrl_cmd_list)
            time.sleep(0.05)

        tester.send_ctrl_command(stop_cmd)
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()

def test_gantry_single_step_negative_move():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_gantry_single_step_test_cmd(speed=gantry_test_vel, negative=True)
        stop_cmd = tester.create_gantry_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        start_time = time.time()
        while time.time() - start_time <= gantry_run_time:
            tester.send_ctrl_command(ctrl_cmd_list)
            time.sleep(0.05)

        tester.send_ctrl_command(stop_cmd)
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()

# ====== 测试小车单步运行 ======
def test_trolley_single_step_move():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=trolley_test_vel)
        stop_cmd = tester.create_trolley_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        start_time = time.time()
        while time.time() - start_time <= trolley_run_time:
            tester.send_ctrl_command(ctrl_cmd_list)
            time.sleep(0.05)

        tester.send_ctrl_command(stop_cmd)
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()
        # # vi_test_thread.join()


def test_trolley_single_step_negative_move():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=trolley_test_vel, negative=True)
        stop_cmd = tester.create_trolley_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        start_time = time.time()
        while time.time() - start_time <= trolley_run_time:
            tester.send_ctrl_command(ctrl_cmd_list)
            time.sleep(0.05)

        tester.send_ctrl_command(stop_cmd)
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()
        # vi_test_thread.join()


# ====== 测试起升单步运行 ======
def test_hoist_single_step_move():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=hoist_test_vel)
        stop_cmd = tester.create_hoist_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        start_time = time.time()
        while time.time() - start_time <= hoist_run_time:
            tester.send_ctrl_command(ctrl_cmd_list)
            time.sleep(0.05)

        tester.send_ctrl_command(stop_cmd)
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()

def test_hoist_single_step_negative_move():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=hoist_test_vel, negative=True)
        stop_cmd = tester.create_hoist_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        start_time = time.time()
        while time.time() - start_time <= hoist_run_time:
            tester.send_ctrl_command(ctrl_cmd_list)
            time.sleep(0.05)

        tester.send_ctrl_command(stop_cmd)
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()

# ====== 测试执行示例 ======
def test_record():
    tester, test_thread = init_and_start_control_interface_tester()
    receiver, receive_thread = init_and_start_MC116_receiver()
    time.sleep(before_send_ct004_sleep_time)
    tester.send_debug_mode()
    time.sleep(after_send_ct004_sleep_time)
    try:
        time.sleep(3)
        i = 500
        while True:
            # print(tester.gantry_pos)
            print('corner pos:', tester.corner_ld, tester.corner_lu, tester.corner_rd, tester.corner_ru)
            i -= 1
            time.sleep(0.2)

    finally:
        tester.close()
        test_thread.join()


# ====== 测试小车速度相应 ======
def test_trolley_step_response():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=0.5)
        stop_cmd = tester.create_trolley_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        start_time = time.time()
        while time.time() - start_time <= trolley_run_time:
            send_speed = -1.16
            
            ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=send_speed)
            tester.send_ctrl_command(ctrl_cmd_list)

            time.sleep(0.05)
            print(f'ref:{send_speed}, vel:{tester.plc_info.trolley_velocity}, pos:{tester.plc_info.trolley_pos}')
            tester.record_data("send_trolley_velocity", send_speed)
            tester.record_data("trolley_velocity", tester.plc_info.trolley_velocity)
            tester.record_data("trolley_pos", tester.plc_info.trolley_pos)
        
        save_dir = os.path.join("/home/dnt/ws_ros2_rtg/ros_bag/debug", time.strftime('%Y%m%d_%H%M%S'))        
        tester.save_data("trolley_velocity", save_dir)
        tester.save_data("trolley_pos", save_dir)
        tester.save_data("send_trolley_velocity", save_dir)

        tester.send_ctrl_command(stop_cmd)

    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()

# ====== 测试起升速度相应 ======
def test_hoist_step_response():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=0.5)
        stop_cmd = tester.create_trolley_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        start_time = time.time()
        t = time.time() - start_time
        while t <= hoist_run_time:
            t = time.time() - start_time
            send_speed = 1.2 if t < 13 else 0.0
            ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=send_speed)
            tester.send_ctrl_command(ctrl_cmd_list)
            time.sleep(0.05)
            print(f't:{t:.2f}, ref:{send_speed}, vel:{tester.plc_info.hoist_velocity}, pos:{tester.plc_info.hoist_height}')
            tester.record_data("send_hoist_velocity", send_speed)
            tester.record_data("hoist_velocity", tester.plc_info.hoist_velocity)
            tester.record_data("hoist_height", tester.plc_info.hoist_height)
        
        save_dir = os.path.join("/home/dnt/ws_ros2_rtg/ros_bag/debug", time.strftime('%Y%m%d_%H%M%S'))        
        tester.save_data("send_hoist_velocity", save_dir)
        tester.save_data("hoist_velocity", save_dir)
        tester.save_data("hoist_height", save_dir)

        tester.send_ctrl_command(stop_cmd)

    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()

# ====== 测试大车速度响应 ======
def test_gantry_response():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        v1, v2, v3, v4 = 0.5, 0.5, 0.4, 0.4
        ctrl_cmd_list = [
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_1.value, value=v1),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_2.value, value=v2),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_3.value, value=v3),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_4.value, value=v4),
        ]

        stop_cmd = tester.create_gantry_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

 
        start_time = time.time()
        while time.time() - start_time <= 10:
            tester.send_ctrl_command(ctrl_cmd_list)
            print(f'v1:{v1}, v2:{v2}, v3:{v3}, v4:{v4}, agss1:{tester.plc_info.agss1}, agss2:{tester.plc_info.agss1}')
            tester.record_data("send_GANTRY_VEL_1", v1)
            tester.record_data("send_GANTRY_VEL_2", v2)
            tester.record_data("send_GANTRY_VEL_3", v3)
            tester.record_data("send_GANTRY_VEL_4", v4)
            tester.record_data("response_GANTRY_VEL_1", tester.plc_info.gantry_velocity_1)
            tester.record_data("response_GANTRY_VEL_2", tester.plc_info.gantry_velocity_2)
            tester.record_data("response_GANTRY_VEL_3", tester.plc_info.gantry_velocity_3)
            tester.record_data("response_GANTRY_VEL_4", tester.plc_info.gantry_velocity_4)        

            time.sleep(0.05)

        tester.send_ctrl_command(stop_cmd)

        save_dir = os.path.join("/home/dnt/ws_ros2_rtg/ros_bag/debug", time.strftime('%Y%m%d_%H%M%S'))        
        tester.save_data("send_GANTRY_VEL_1", save_dir)
        tester.save_data("send_GANTRY_VEL_2", save_dir)
        tester.save_data("send_GANTRY_VEL_3", save_dir)
        tester.save_data("send_GANTRY_VEL_4", save_dir)
        tester.save_data("response_GANTRY_VEL_1", save_dir)
        tester.save_data("response_GANTRY_VEL_2", save_dir)
        tester.save_data("response_GANTRY_VEL_3", save_dir)
        tester.save_data("response_GANTRY_VEL_4", save_dir)


    except Exception as e:
        tester.emergency_stop()
        print(e.with_traceback(None))
    finally:
        tester.close()
        test_thread.join()
        # vi_test_thread.join()





## 位置反馈控制
class PIDParameters:  # parameters for PID controller
    def __init__(self, kp, ki, kd, lower, upper):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.lower = lower
        self.upper = upper

class PIDController:  # PID controller
    def __init__(self, parameters: PIDParameters):
        self.parameters = parameters
        self.error = 0
        self.last_error = 0
        self.sum_error = 0

    def calculate_output(self, reference, feedback):  # calculate control signal
        self.error = reference - feedback
        self.sum_error += self.error
        u = 1.0 * self.parameters.kp * self.error + self.parameters.ki * self.sum_error + self.parameters.kd * (self.error - self.last_error)
        if u < self.parameters.lower:
            u = self.parameters.lower
        elif u > self.parameters.upper:
            u = self.parameters.upper
        self.last_error = self.error
        return u

    def reset(self):  # reset error, sum of error & error of error
        self.error = 0
        self.last_error = 0
        self.sum_error = 0

class PosPlanner:  # position planner for position controller
    def __init__(self, v, a):
        self.V = v
        self.a = a
        self.v = self.V
        self.start = 0
        self.end = 0
        self.s = 0
        self.t = 0
        self.cur = 0

    def reset(self):
        self.v = self.V
        self.start = 0
        self.end = 0
        self.s = 0
        self.t = 0
        self.cur = 0

    def set(self, start, end):
        self.start = start
        self.end = end
        self.s = abs(self.start - self.end)
        if (self.v ** 2)/self.a > self.s:
            self.v = math.sqrt(self.s * self.a)

    def get_pos_from_zero(self):
        if abs(self.v) < 0.001:
            return self.s
        if self.t < self.v / self.a:
            t = self.t
            x0 = 0
            dx = 0.5 * self.a * (t ** 2)
            x = x0 + dx
        elif self.t < self.s / self.v:
            t = self.t - (self.v / self.a)
            x0 = (self.v ** 2) / self.a / 2
            dx = self.v * t
            x = x0 + dx
        elif self.t < self.s / self.v + self.v / self.a:
            t = self.t - (self.s / self.v)
            x0 = self.s - (self.v ** 2) / self.a / 2
            dx = self.v * t - self.a * (t ** 2) / 2
            x = x0 + dx
        else:
            x = self.s
        return x

    def step(self, t):
        self.t = t
        dx = self.get_pos_from_zero()
        if self.start < self.end:
            x = self.start + dx
        elif self.start == self.end:
            x = self.end
        else:
            x = self.start - dx
        return x
    
class VelPlanner:  # position planner for position controller
    def __init__(self, V, a, start, end):
        self.V = V
        self.a = a
        self.T = V/a
        self.start = start
        self.end = end
        self.s = abs(start-end)
        if (self.V**2) / self.a > self.s:
            self.V = math.sqrt(self.s / (self.a))
            

    def step(self, t):
        if t < self.V / self.a:
            dt = t
            v0 = 0
            dv = self.a * dt
            v = v0 + dv   
        elif t < self.s / self.V:
            v = self.V
        elif t < self.s / self.V + self.V / self.a:
            dt = t - (self.s / self.V)
            v0 = self.V
            dv = -self.a * dt
            v = v0 + dv
        else:
            v = 0.0
        if self.start > self.end:
            v = -v
        return v    
    
# ====== 测试起升位置控制 ======
hoist_run_time = 60  # 起升运行时间
def test_hoist_move():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=0.5)
        stop_cmd = tester.create_trolley_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        planner = PosPlanner(v=1, a=0.11)
        controller_param = PIDParameters(kp=0.5, ki=0, kd=0, lower=-1, upper=1)
        controller = PIDController(controller_param)
        start = tester.plc_info.hoist_height
        end = 10

        planner.set(start, end)

        start_time, t = time.time(), 0
        while t <= hoist_run_time:
            t = time.time() - start_time
            pos_ref = planner.step(t)
            vel_ref = controller.calculate_output(pos_ref, tester.plc_info.hoist_height)
            ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=float(vel_ref))
            tester.send_ctrl_command(ctrl_cmd_list)
            time.sleep(0.05)

            print(f't:{t:.2f}, ref:{vel_ref:.3f}, pos:{tester.plc_info.hoist_height:.3f}, vel:{tester.plc_info.hoist_velocity:.3f}')
            
            tester.record_data("send_hoist_velocity", vel_ref)
            tester.record_data("hoist_velocity", tester.plc_info.hoist_velocity)
            tester.record_data("hoist_height", tester.plc_info.hoist_height)

            if tester.plc_info.hoist_height>=end and abs(tester.plc_info.hoist_height-end) < 0.05:
                ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=float(0))
                tester.send_ctrl_command(ctrl_cmd_list)
                break

        save_dir = os.path.join("/home/dnt/ws_ros2_rtg/ros_bag/debug", time.strftime('%Y%m%d_%H%M%S'))        
        tester.save_data("send_hoist_velocity", save_dir)
        tester.save_data("hoist_velocity", save_dir)
        tester.save_data("hoist_height", save_dir)

        tester.send_ctrl_command(stop_cmd)

    except Exception as e:
        tester.emergency_stop()
        print(e.with_traceback(None))
    finally:
        tester.close()
        test_thread.join()  

# ====== 测试小车位置控制 ======
trolley_run_time = 40  # 小车运行时间
def test_trolley_move():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=0.5)
        stop_cmd = tester.create_trolley_stop_cmd()
        
        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        planner = PosPlanner(v=1.16, a=1.0)
        controller_param = PIDParameters(kp=0.4, ki=0, kd=0.2, lower=-1.16, upper=1.16)
        controller = PIDController(controller_param)
        start = tester.plc_info.trolley_pos
        end = 10
        planner.set(start, end)

        start_time, t = time.time(), 0
        while t <= trolley_run_time:
            t = time.time() - start_time
            pos_ref = planner.step(t)
            vel_ref = controller.calculate_output(pos_ref, tester.plc_info.trolley_pos)
            if abs(vel_ref) < 0.030 and abs(vel_ref) > 0.005:
                vel_ref = 0.030 if vel_ref > 0 else -0.030 
            ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=float(vel_ref))
            tester.send_ctrl_command(ctrl_cmd_list)
            time.sleep(0.05)

            print(f't:{t:.2f}, ref:{vel_ref:.3f}, pos:{tester.plc_info.trolley_pos:.3f}, vel:{tester.plc_info.trolley_velocity:.3f}')
            
            tester.record_data("send_trolley_velocity", vel_ref)
            tester.record_data("trolley_velocity", tester.plc_info.trolley_velocity)
            tester.record_data("trolley_pos", tester.plc_info.trolley_pos)
            if abs(tester.plc_info.trolley_pos-end) < 0.01 or ((tester.plc_info.trolley_pos-end)*(start-end)<0):
                ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=float(0))
                tester.send_ctrl_command(ctrl_cmd_list)
                break

        save_dir = os.path.join("/home/dnt/ws_ros2_rtg/ros_bag/debug", time.strftime('%Y%m%d_%H%M%S'))        
        tester.save_data("trolley_velocity", save_dir)
        tester.save_data("trolley_pos", save_dir)
        tester.save_data("send_trolley_velocity", save_dir)
        tester.send_ctrl_command(stop_cmd)
    except Exception as e:
        tester.emergency_stop()
        print(e.with_traceback(None))
    finally:
        tester.emergency_stop()
        tester.close()
        test_thread.join()

def test_gantry_correction():
    tester, test_thread = init_and_start_control_interface_tester()
    control_param_1 = PIDParameters(kp=0.01, ki=0, kd=0, lower=-0.07, upper=0.07)
    controller_1 = PIDController(control_param_1)
    control_param_2 = PIDParameters(kp=0.06, ki=0, kd=0.0, lower=-0.14, upper=0.14)
    controller_2 = PIDController(control_param_2)
    try:
        stop_cmd = tester.create_gantry_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        v_m = -0.75
        start_time, t = time.time(), 0
        while t <= 50:
            t = time.time() - start_time
            v = v_m * min(1, t*0.2)
            yaw = tester.plc_info.agss1 - tester.plc_info.agss2
            agss1, agss2, = tester.plc_info.agss1, tester.plc_info.agss2
            agss_max, agss_min, agss_avg = max(agss1, agss2), min(agss1, agss2), agss1/2+agss2/2
            gantry_pos = tester.gantry_pos
            
            if gantry_pos < 5:
                tester.send_ctrl_command(stop_cmd)
                continue
            
            if t < 45:
                # 超出车道保持范围，调整偏航角进行纠正
                yaw_target = 0
                if agss_avg < 875 and v < 0:
                    yaw_target = 100
                elif agss_avg > 925 and v < 0:
                    yaw_target = -100

                if agss_avg < 875 and v > 0:
                    yaw_target = -100
                elif agss_avg > 925 and v > 0:
                    yaw_target = 100 
                correction = 0
                correction = controller_1.calculate_output(yaw_target, yaw)
                vl, vr = v-correction, v+correction
                ctrl_cmd_list = [
                    CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_1.value, value=vl),
                    CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_2.value, value=vl),
                    CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_3.value, value=vr),
                    CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_4.value, value=vr),
                ]
                tester.send_ctrl_command(ctrl_cmd_list)
            else:
                vr, vl = 0, 0
                tester.send_ctrl_command(stop_cmd)

            print(f't:{t:.2f}, yaw:{yaw}, vl:{vl:.2f}, vr:{vr:.2f}, agss1:{agss1}, agss2:{agss2}')
            tester.record_data("agss1", agss1)
            tester.record_data("agss2", agss2)
            tester.record_data("send_GANTRY_VEL_1", vr)
            tester.record_data("send_GANTRY_VEL_2", vr)
            tester.record_data("send_GANTRY_VEL_3", vl)
            tester.record_data("send_GANTRY_VEL_4", vl)
            tester.record_data("response_GANTRY_VEL_1", tester.plc_info.gantry_velocity_1)
            tester.record_data("response_GANTRY_VEL_2", tester.plc_info.gantry_velocity_2)
            tester.record_data("response_GANTRY_VEL_3", tester.plc_info.gantry_velocity_3)
            tester.record_data("response_GANTRY_VEL_4", tester.plc_info.gantry_velocity_4)        

            time.sleep(0.05)

        tester.send_ctrl_command(stop_cmd)
        save_dir = os.path.join("/home/dnt/ws_ros2_rtg/ros_bag/debug", time.strftime('%Y%m%d_%H%M%S'))        
        tester.save_data('agss1', save_dir)
        tester.save_data('agss2', save_dir)

    except Exception as e:
        tester.emergency_stop()
        print(e.with_traceback(None))
    finally:
        tester.close()
        test_thread.join()
        # vi_test_thread.join()

s = -5
offset = 0
def test_gantry_move():
    tester, test_thread = init_and_start_control_interface_tester()
    control_param = PIDParameters(kp=0.01, ki=0, kd=0, lower=-0.07, upper=0.07)
    controller = PIDController(control_param)
    gantry_control_param = PIDParameters(kp=0.25, ki=0, kd=0.0, lower=-0.75, upper=0.75)
    gantry_controller = PIDController(gantry_control_param)
    start = -100
    while start < 0:
        start = tester.gantry_pos
        time.sleep(0.1)
    end = start + s + offset if s < 0 else start + s - offset 
    print(f'start:{start:.2f}, end:{end:.2f}')
    planner = PosPlanner(v=0.75, a=0.15)
    planner.set(start, end)
    try:
        stop_cmd = tester.create_gantry_stop_cmd()
        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        start_time, t = time.time(), 0
        last_t = t
        while t <= 60:
            t = time.time() - start_time
            if abs(last_t - t) > 0.1:
                print(f't:{t:.2f}, send_time:{send_time:.4f}, sleep_time:{sleep_time:.4f}')
                tester.send_ctrl_command(stop_cmd)
                break
            last_t = t
            yaw = tester.plc_info.agss1 - tester.plc_info.agss2
            agss1, agss2, = tester.plc_info.agss1, tester.plc_info.agss2
            agss_max, agss_min, agss_avg = max(agss1, agss2), min(agss1, agss2), agss1/2+agss2/2
            gantry_pos, gantry_angle, gantry_deviation = tester.gantry_pos, tester.gantry_angle, tester.gantry_deviation
                
            if (abs(gantry_pos-end) < 0.1) or (((gantry_pos-end)*(start-end)<0) and t > 5):  
                tester.send_ctrl_command(stop_cmd)
                print('Gantry arrives.')
                break
            if gantry_pos >= 70 and gantry_pos <= 30:
                tester.send_ctrl_command(stop_cmd)
                print('Gantry out of range!')
                break
            
            pos_ref = planner.step(t)
            v = -gantry_controller.calculate_output(pos_ref, gantry_pos)
            # if v == 0 and abs(gantry_pos-end) > 0.1:
            #     v = 0.1 if end < start else -0.1
            

            # 超出车道保持范围，调整偏航角进行纠正
            yaw_target = 0
            if agss_avg < 830 and v < 0:
                yaw_target = 50
            elif agss_avg > 970 and v < 0:
                yaw_target = -50

            if agss_avg < 830 and v > 0:
                yaw_target = -50
            elif agss_avg > 970 and v > 0:
                yaw_target = 50
                
            # 运动末端调整车身朝向
            if abs(gantry_pos - end) < s/5:
                yaw_target = 0
                
            correction = controller.calculate_output(yaw_target, yaw)
            if abs(correction) > abs(v):
                correction = abs(v) if correction > 0 else -abs(v)
            vl, vr = v-correction, v+correction
            vl, vr = 0, 0
            t0 = time.time()
            ctrl_cmd_list = [ 
                CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_1.value, value=vl),
                CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_2.value, value=vl),
                CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_3.value, value=vr),
                CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_4.value, value=vr),
            ]
            tester.send_ctrl_command(ctrl_cmd_list)
            send_time = time.time() - t0
            print(f't:{t:.2f}')
            # print(f't:{t:.2f}, send_t:{send_time:.1f}, sleep_time:{sleep_time:.2f}, v:{v:.2f}, correction:{correction:.2f}')
            # print(f'diff:{yaw}, avg:{agss_avg}, pos:{gantry_pos:.2f}, real_v:{tester.plc_info.gantry_velocity_1:.2f}')
            tester.record_data("agss1", agss1)
            tester.record_data("agss2", agss2)
            tester.record_data("gantry_pos", gantry_pos)
            tester.record_data("gantry_angle", gantry_angle)
            tester.record_data("gantry_deviation", gantry_deviation)   
            with lock:     
                t0 = time.time()
                time.sleep(0.05)
                sleep_time = time.time() - t0
        tester.send_ctrl_command(stop_cmd)
        time.sleep(5)
        print(f'Expect:{s:.2f}, Actual:{tester.gantry_pos-start:.2f}, Yaw:{tester.plc_info.agss1-tester.plc_info.agss2}')
        save_dir = os.path.join("/home/dnt/ws_ros2_rtg/ros_bag/debug", time.strftime('%Y%m%d_%H%M%S'))        
        # tester.save_data('agss1', save_dir)
        # tester.save_data('agss2', save_dir)
        # tester.save_data('gantry_pos', save_dir)
        # tester.save_data('gantry_angle', save_dir)
        # tester.save_data('gantry_deviation', save_dir)
        
    except Exception as e:
        tester.emergency_stop()
        print(e.with_traceback(None))
    finally:
        tester.emergency_stop()
        tester.close()
        test_thread.join()
        
def test_lock():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        stop_cmd = tester.create_trolley_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        ctrl_cmd_list = [
            CmdSet(cmd=CtrlCommandEnum.TWIST_LOCK.value, value=0)
        ]
        print('lock')
        tester.send_ctrl_command(ctrl_cmd_list)
        time.sleep(8)
        ctrl_cmd_list = [
            CmdSet(cmd=CtrlCommandEnum.TWIST_LOCK.value, value=1)
        ]
        print('unlock')

        tester.send_ctrl_command(ctrl_cmd_list)
        time.sleep(10)
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()
        
def test_flipper():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        stop_cmd = tester.create_trolley_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)

        ctrl_cmd_list = [
            CmdSet(cmd=CtrlCommandEnum.FLIPPER_MULTI.value, value=int(0b1010))
        ]
        tester.send_ctrl_command(ctrl_cmd_list)
        start_time = time.time()
        while not tester.plc_info.flipper_left_down:
            time.sleep(0.01)
        t = time.time() - start_time
        time.sleep(3)
        print(f'left flipper down consumed time:{t}')
        ctrl_cmd_list = [
            CmdSet(cmd=CtrlCommandEnum.FLIPPER_MULTI.value, value=int(0b1010))
        ]
        tester.send_ctrl_command(ctrl_cmd_list)
        start_time = time.time()
        while tester.plc_info.flipper_left_down:
            time.sleep(0.01)
        t = time.time() - start_time
        print(f'left flipper up consumed time:{t}')
        
        ctrl_cmd_list = [
            CmdSet(cmd=CtrlCommandEnum.FLIPPER_MULTI.value, value=int(0b0101))
        ]
        tester.send_ctrl_command(ctrl_cmd_list)
        start_time = time.time()
        while not tester.plc_info.flipper_right_down:
            time.sleep(0.01)
        t = time.time() - start_time
        time.sleep(3)
        print(f'right flipper down consumed time:{t}')
        ctrl_cmd_list = [
            CmdSet(cmd=CtrlCommandEnum.FLIPPER_MULTI.value, value=int(0b0101))
        ]
        tester.send_ctrl_command(ctrl_cmd_list)
        start_time = time.time()
        while tester.plc_info.flipper_right_down:
            time.sleep(0.01)
        t = time.time() - start_time
        print(f'right flipper up consumed time:{t}')
        
        ctrl_cmd_list = [
            CmdSet(cmd=CtrlCommandEnum.FLIPPER_MULTI.value, value=int(0b1111))
        ]
        tester.send_ctrl_command(ctrl_cmd_list)
        start_time = time.time()
        while (not tester.plc_info.flipper_left_down) or (not tester.plc_info.flipper_left_down):
            time.sleep(0.01)
        t = time.time() - start_time
        print(f'all flipper down consumed time:{t}')
        ctrl_cmd_list = [
            CmdSet(cmd=CtrlCommandEnum.FLIPPER.value, value=0)
        ]
        tester.send_ctrl_command(ctrl_cmd_list)
        start_time = time.time()
        while tester.plc_info.flipper_left_down:
            time.sleep(0.01)
        t = time.time() - start_time
        print(f'all flipper up consumed time:{t}')
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()

def test_spreader_home():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        stop_cmd = tester.create_trolley_stop_cmd()

        # time.sleep(before_send_ct004_sleep_time)
        # tester.send_debug_mode()
        # time.sleep(after_send_ct004_sleep_time)

        # ctrl_cmd_list = [
        #     CmdSet(cmd=CtrlCommandEnum.SPREADER_HOME.value, value=1)
        # ]
        # tester.send_ctrl_command(ctrl_cmd_list)

        tester.send_normal_mode()

    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()
        
def test_spreader():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        stop_cmd = tester.create_trolley_stop_cmd()

        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)
        start_time = time.time()
        t = 0
        count = 0
        while True:
            t = time.time() - start_time
            if t > 10:
                break
            if count == 0 and t > 0:
                ctrl_cmd_list = [
                    CmdSet(cmd=CtrlCommandEnum.SPREADER_ACTION.value, value=11)
                ]
                tester.send_ctrl_command(ctrl_cmd_list)
                print(ctrl_cmd_list)
                count += 1
            if count == 1 and t > 2:
                ctrl_cmd_list = [
                    CmdSet(cmd=CtrlCommandEnum.SPREADER_ACTION.value, value=10)
                ]
                tester.send_ctrl_command(ctrl_cmd_list)
                count += 1
                print(ctrl_cmd_list)
            zeta = tester.spreader_zeta
            tester.record_data('zeta', zeta)
            print(f'zeta:{zeta:.4f}, state:{count}')
            time.sleep(0.05)
        save_dir = os.path.join("/home/dnt/ws_ros2_rtg/ros_bag/debug", time.strftime('%Y%m%d_%H%M%S'))        
        tester.save_data('zeta', save_dir)
        
    except Exception as e:
        tester.emergency_stop()
        traceback.print_exc()
    finally:
        tester.close()
        test_thread.join()
        
def test_manual_auto_steering():
    tester, test_thread = init_and_start_control_interface_tester()
    control_param = PIDParameters(kp=0.01, ki=0, kd=0, lower=-0.07, upper=0.07)
    controller = PIDController(control_param)
    try:
        stop_cmd = tester.create_gantry_stop_cmd()
        time.sleep(before_send_ct004_sleep_time)
        tester.send_auto_steering()
        time.sleep(after_send_ct004_sleep_time)
        while True:
            start_time, t = time.time(), 0
            real_v = 0
            last_v = 0
            while tester.plc_info.ctrl_mode_manual and tester.plc_info.ctrl_mode_remote and tester.plc_info.gantry_move_assist and tester.plc_info.joystick_gantry_fb:
                t = time.time() - start_time
                yaw = tester.plc_info.agss1 - tester.plc_info.agss2
                agss1, agss2, = tester.plc_info.agss1, tester.plc_info.agss2
                agss_max, agss_min, agss_avg = max(agss1, agss2), min(agss1, agss2), agss1/2+agss2/2
                gantry_pos, gantry_angle, gantry_deviation = tester.gantry_pos, tester.gantry_angle, tester.gantry_deviation
                    
                # if gantry_pos >= 70 and gantry_pos <= 30:
                #     tester.send_ctrl_command(stop_cmd)
                #     print('Gantry out of range!')
                #     break
                
                v = max(min(tester.plc_info.joystick_gantry_fb/255.0*1.5, 1.), -1.)
                if abs(v - last_v) > 0.05 * 0.33:
                    if v > last_v:
                        v = last_v + 0.05 * 0.33
                    else:
                        v = last_v - 0.05 * 0.33
                last_v = v
                # 超出车道保持范围，调整偏航角进行纠正
                yaw_target = 0
                if agss_avg < 875 and v < 0:
                    yaw_target = 50
                elif agss_avg > 925 and v < 0:
                    yaw_target = -50

                if agss_avg < 875 and v > 0:
                    yaw_target = -50
                elif agss_avg > 925 and v > 0:
                    yaw_target = 50
                
                correction = controller.calculate_output(yaw_target, yaw)
                if abs(correction) > abs(v):
                    correction = abs(v) if correction > 0 else -abs(v)
                vl, vr = v-correction, v+correction
                ctrl_cmd_list = [ 
                    CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_1.value, value=vl),
                    CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_2.value, value=vl),
                    CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_3.value, value=vr),
                    CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_4.value, value=vr),
                ]
                tester.send_ctrl_command(ctrl_cmd_list)
                real_v = (tester.plc_info.gantry_velocity_1 + tester.plc_info.gantry_velocity_2 + tester.plc_info.gantry_velocity_3 + tester.plc_info.gantry_velocity_4)/4
                real_c = (tester.plc_info.gantry_velocity_3+tester.plc_info.gantry_velocity_4)/4 - (tester.plc_info.gantry_velocity_1+tester.plc_info.gantry_velocity_2)/4
                print(f'yaw:{yaw}, vl:{vl:.2f}, vr:{vr:.2f}, agss1:{agss1}, agss2:{agss2}, real_v:{real_v:.2f}, real_c:{real_c:.2f}')      
                time.sleep(0.05)
            tester.send_ctrl_command(stop_cmd)
            time.sleep(0.1)
            
            
    except Exception as e:
        tester.emergency_stop()
        print(e.with_traceback(None))
    finally:
        tester.emergency_stop()
        tester.close()
        test_thread.join()
        
def move_trolley(tester, end):
    ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=0.5)
    stop_cmd = tester.create_trolley_stop_cmd()
    
    planner = PosPlanner(v=1.16, a=1.0)
    controller_param = PIDParameters(kp=0.4, ki=0, kd=0.2, lower=-1.16, upper=1.16)
    controller = PIDController(controller_param)
    start = tester.plc_info.trolley_pos
    planner.set(start, end)
    print(f'Trolley moves from {start:.2f} to {end:.2f}.')
    start_time, t = time.time(), 0
    while True:
        t = time.time() - start_time
        
        if t > 40:
            tester.send_ctrl_command(stop_cmd)
            raise TimeoutException('Trolley Timeout!')
            break
        if tester.plc_info.joystick_gantry_fb or tester.plc_info.joystick_trolley_fb:
            tester.send_ctrl_command(stop_cmd)
            raise Exception('Joystick Interrupts!')
            break
        if abs(tester.plc_info.trolley_pos-end) < 0.01 or ((tester.plc_info.trolley_pos-end)*(start-end)<0):
            tester.send_ctrl_command(stop_cmd)
            break
        
        pos_ref = planner.step(t)
        vel_ref = controller.calculate_output(pos_ref, tester.plc_info.trolley_pos)
        if abs(vel_ref) < 0.030 and abs(vel_ref) > 0.005:
            vel_ref = 0.030 if vel_ref > 0 else -0.030 
        ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=float(vel_ref))
        tester.send_ctrl_command(ctrl_cmd_list)
        print(f't:{t:.2f}, ref:{vel_ref:.3f}, pos:{tester.plc_info.trolley_pos:.3f}, vel:{tester.plc_info.trolley_velocity:.3f}')
        time.sleep(0.05)
        
    tester.send_ctrl_command(stop_cmd)

def move_gantry(tester, end):
    control_param = PIDParameters(kp=0.01, ki=0, kd=0, lower=-0.07, upper=0.07)
    controller = PIDController(control_param)
    gantry_control_param = PIDParameters(kp=0.25, ki=0, kd=0.0, lower=-0.75, upper=0.75)
    gantry_controller = PIDController(gantry_control_param)
    start = tester.gantry_pos
    end = end
    planner = PosPlanner(v=0.75, a=0.15)
    planner.set(start, end)
    stop_cmd = tester.create_gantry_stop_cmd()
    start_time, t = time.time(), 0
    while True:
        t = time.time() - start_time
        yaw = tester.plc_info.agss1 - tester.plc_info.agss2
        agss1, agss2, = tester.plc_info.agss1, tester.plc_info.agss2
        agss_max, agss_min, agss_avg = max(agss1, agss2), min(agss1, agss2), agss1/2+agss2/2
        gantry_pos, gantry_angle, gantry_deviation = tester.gantry_pos, tester.gantry_angle, tester.gantry_deviation
        
        if t > 60:
            tester.send_ctrl_command(stop_cmd)
            raise TimeoutException('Gantry Timeout!')
            break
        if gantry_pos >= 70 and gantry_pos <= 30:
            tester.send_ctrl_command(stop_cmd)
            raise OutOfRangeException('Gantry Out of Range!')
            break
        if tester.plc_info.joystick_gantry_fb or tester.plc_info.joystick_trolley_fb:
            tester.send_ctrl_command(stop_cmd)
            raise Exception('Joystick Interrupts!')
            break
        if (abs(gantry_pos-end) < 0.03) or (((gantry_pos-end)*(start-end)<0) and t > 5):  
            tester.send_ctrl_command(stop_cmd)
            print('Gantry arrives.')
            break
        
        
        pos_ref = planner.step(t)
        v = -gantry_controller.calculate_output(pos_ref, gantry_pos)

        # 超出车道保持范围，调整偏航角进行纠正
        yaw_target = 0
        if agss_avg < 875 and v < 0:
            yaw_target = 100
        elif agss_avg > 925 and v < 0:
            yaw_target = -100

        if agss_avg < 875 and v > 0:
            yaw_target = -100
        elif agss_avg > 925 and v > 0:
            yaw_target = 100
            
        # 运动末端调整车身朝向
        if abs(gantry_pos - end) < s/5:
            yaw_target = 0
            
        correction = controller.calculate_output(yaw_target, yaw)
        if abs(correction) > abs(v):
            correction = abs(v) if correction > 0 else -abs(v)
        if abs(gantry_pos-end)<0.2:
            correction = 0
        vl, vr = v-correction, v+correction
        ctrl_cmd_list = [ 
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_1.value, value=vl),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_2.value, value=vl),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_3.value, value=vr),
            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_4.value, value=vr),
        ]
        tester.send_ctrl_command(ctrl_cmd_list)
        
        print(f't:{t:.2f}, vr:{vr:.2f}, vl:{vl:.2f}', end=' ')
        print(f'diff:{yaw}, avg:{agss_avg}, pos:{gantry_pos:.2f}, real_v:{tester.plc_info.gantry_velocity_1:.2f}')
        time.sleep(0.05)
    tester.send_ctrl_command(stop_cmd)

def move_hoist(tester, end):
    ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=0.5)
    planner = PosPlanner(v=1, a=0.11)
    controller_param = PIDParameters(kp=0.5, ki=0, kd=0, lower=-1, upper=1)
    controller = PIDController(controller_param)
    start = tester.plc_info.hoist_height
    planner.set(start, end)
    
    start_time, t = time.time(), 0
    t_ = 100
    while True:
        t = time.time() - start_time
        if t > 60:
            ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=float(0))
            tester.send_ctrl_command(ctrl_cmd_list)
            raise TimeoutException('Hoist Timeout!')
            break
        if tester.plc_info.joystick_gantry_fb or tester.plc_info.joystick_trolley_fb:
            ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=float(0))
            tester.send_ctrl_command(ctrl_cmd_list)            
            raise Exception('Joystick Interrupts!')
            break
        if tester.plc_info.hoist_height>=end and abs(tester.plc_info.hoist_height-end) < 0.05:
            ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=float(0))
            tester.send_ctrl_command(ctrl_cmd_list)
            break
        pos_ref = planner.step(t)
        vel_ref = controller.calculate_output(pos_ref, tester.plc_info.hoist_height)
        ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=float(vel_ref))
        tester.send_ctrl_command(ctrl_cmd_list)

        print(f't:{t:.2f}, ref:{vel_ref:.3f}, pos:{tester.plc_info.hoist_height:.3f}, vel:{tester.plc_info.hoist_velocity:.3f}')
        time.sleep(0.05)
    ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=float(0))
    tester.send_ctrl_command(ctrl_cmd_list)

def find_nearest_pos(l, x):
    res = 1e10
    for i in l:
        if abs(i-x) < abs(res-x):
            res = i
    return res
    

def test_auto_alignment():
    tester, test_thread = init_and_start_control_interface_tester()
    receiver, receiver_thread = init_and_start_MC116_receiver()
    while not receiver.auto_alignment_info:
        print('Waiting for command.')
        time.sleep(0.1)
    print('Alignment Type: ', receiver.auto_alignment_info.auto_alignment)
    rows = [0.45, 3.65, 6.31, 9.254, 12, 15, 17.8]
    row_target = find_nearest_pos(rows, tester.plc_info.trolley_pos)
    bays = [59.73]
    bay_target = find_nearest_pos(bays, tester.gantry_pos)
    time.sleep(before_send_ct004_sleep_time)
    tester.send_auto_alignment(type=receiver.auto_alignment_info.auto_alignment, state=1)
    time.sleep(after_send_ct004_sleep_time)
    try:
        if receiver.auto_alignment_info.auto_alignment == 1:
            print('Move gantry.')
            move_gantry(tester, bay_target)
            time.sleep(5)
        elif receiver.auto_alignment_info.auto_alignment == 2:
            print('Move Trolley.')
            move_trolley(tester, row_target)
            time.sleep(2)
    except Exception as e:
        tester.emergency_stop()
        time.sleep(before_send_ct004_sleep_time)
        tester.send_auto_alignment(type=receiver.auto_alignment_info.auto_alignment, state=3)
        time.sleep(after_send_ct004_sleep_time)
        print(e.with_traceback(None))
    finally:
        time.sleep(before_send_ct004_sleep_time)
        tester.send_auto_alignment(type=receiver.auto_alignment_info.auto_alignment, state=2)
        time.sleep(after_send_ct004_sleep_time)
        tester.emergency_stop()
        tester.close()
        receiver.close()
        test_thread.join()
        receiver_thread.join()
                
def test_land_ctrl():
    tester, test_thread = init_and_start_control_interface_tester()
    
    time.sleep(before_send_ct004_sleep_time)
    tester.send_debug_mode()
    time.sleep(after_send_ct004_sleep_time)
    hover_height = 3.5
    try:
        move_hoist(tester, hover_height)
        time.sleep(2)
        start_time = time.time()
        t = 0
        flag = 0
        while True:
            t = time.time() - start_time
            if t > 40:
                ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=float(0))
                tester.send_ctrl_command(ctrl_cmd_list)
                raise Exception('Land Control Timeouts.')
            if tester.plc_info.spreader_landed:
                ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=float(0))
                tester.send_ctrl_command(ctrl_cmd_list)
                break
            if np.linalg.norm(tester.line_ld - np.array([965, 448])) < 100 and \
                np.linalg.norm(tester.line_lu - np.array([962, 575])) < 100 and \
                np.linalg.norm(tester.line_rd - np.array([974, 538])) < 100 and \
                np.linalg.norm(tester.line_ru - np.array([977, 602])) < 100:
                flag = 1
            if flag:
                ctrl_cmd_list = tester.create_hoist_single_step_test_cmd(speed=float(-0.2))
                tester.send_ctrl_command(ctrl_cmd_list)
            print('corner pos:', tester.corner_ld, tester.corner_lu, tester.corner_rd, tester.corner_ru)
            # print('line   pos:', tester.line_ld, tester.line_lu, tester.line_rd, tester.line_ru)
            time.sleep(0.1)
    except Exception as e:
        tester.emergency_stop()
        print(e.with_traceback(None))
    finally:
        tester.emergency_stop()
        tester.close()
        test_thread.join()

trolley_run_time = 30
def test_anti_sway_open_loop():
    tester, test_thread = init_and_start_control_interface_tester()
    try:
        ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=0.5)
        stop_cmd = tester.create_trolley_stop_cmd()
        
        time.sleep(before_send_ct004_sleep_time)
        tester.send_debug_mode()
        time.sleep(after_send_ct004_sleep_time)
        v_max = 0.5
        end = 5
        planner = VelPlanner(V=v_max, a=v_max/(2*math.pi*math.sqrt((21-tester.plc_info.hoist_height)/9.81)), start=tester.plc_info.trolley_pos, end=...)

        start_time, t = time.time(), 0
        vel_ref = 0
        while t < trolley_run_time:
            t = time.time() - start_time
            vel_ref = planner.step(t)
            
            ctrl_cmd_list = tester.create_trolley_single_step_test_cmd(speed=float(vel_ref))
            tester.send_ctrl_command(ctrl_cmd_list)
            time.sleep(0.05)

            print(f't:{t:.2f}, ref:{vel_ref:.3f}, pos:{tester.plc_info.trolley_pos:.3f}, vel:{tester.plc_info.trolley_velocity:.3f}')
            
            tester.record_data("send_trolley_velocity", vel_ref)
            tester.record_data("trolley_velocity", tester.plc_info.trolley_velocity)
            tester.record_data("trolley_pos", tester.plc_info.trolley_pos)
            tester.record_data("theta", tester.spreader_theta)

        save_dir = os.path.join("/home/dnt/ws_ros2_rtg/ros_bag/debug", time.strftime('%Y%m%d_%H%M%S'))        
        tester.save_data("trolley_velocity", save_dir)
        tester.save_data("trolley_pos", save_dir)
        tester.save_data("send_trolley_velocity", save_dir)
        tester.save_data("theta", save_dir)
        tester.send_ctrl_command(stop_cmd)
    except Exception as e:
        tester.emergency_stop()
        print(e.with_traceback(None))
    finally:
        tester.emergency_stop()
        tester.close()
        test_thread.join()