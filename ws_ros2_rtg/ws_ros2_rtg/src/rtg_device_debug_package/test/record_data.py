import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package import plc_utils
from rtg_common_package.data_objects.api_msg import PlcRtgStatus, GantryPositionData, StackLandPosition, TruckLandPosition
from rtg_common_package.event import Rtg_event_bus, PlcUpdateEvent, GantryPositionUpdateEvent, StackLandPositionUpdateEvent, TruckLandPositionUpdateEvent, SpreaderPositionStatus
from rtg_dao_package.entity import PlcConfig
from rtg_dao_package.entity_manager import PlcDao
from sensor_device_interfaces.msg._plc_msg import PlcMsg 
from rtg_algorithm_interfaces.msg import GantryPosMsg, StackLandDetMsg, TruckLandPos, SpreaderPosMsg
from sensor_device_interfaces.msg import ImuMsg
from rclpy.qos import qos_profile_sensor_data
import traceback
from typing import Optional
import pickle
import time
from RectFitter import RectFitter
from math import pi
import numpy as np

def save_list(data, filename):
    with open(filename, "wb") as f:
        pickle.dump(data, f)

def load_list(filename):
    with open(filename, "rb") as f:
        data = pickle.load(f)
    return data

def ros_to_msg_stackland(msg: StackLandDetMsg):
    return StackLandPosition(
        has_corner=msg.has_corner,
        corner_lu=list(msg.corner_lu),
        corner_ld=list(msg.corner_ld),
        corner_ru=list(msg.corner_ru),
        corner_rd=list(msg.corner_rd),
        has_line=msg.has_line,
        line_lu=list(msg.line_lu),
        line_ld=list(msg.line_ld),
        line_ru=list(msg.line_ru),
        line_rd=list(msg.line_rd)
    )

def ros_to_msg_spreaderposition(msg: SpreaderPosMsg):
    return SpreaderPositionStatus(
        has_spreader=msg.has_spreader,
        spreader_x=msg.spreader_x,
        spreader_y=msg.spreader_y,
        spreader_z=msg.spreader_z,
        spreader_theta=msg.spreader_theta,
        spreader_zeta=msg.spreader_zeta,
        spreader_roll=msg.spreader_roll,
        spreader_pitch=msg.spreader_pitch
    )

vision_result, flag1 = [], True
imu_result, flag2 = [], True

    
class MsgWriteNode(Node):
    node_name = "MsgWriteNode"

    def __init__(self):
        super().__init__(self.node_name)
        self.plc_dao: PlcDao = PlcDao()
        self.plc_info: Optional[PlcRtgStatus] = None
        self.stack_land_pos: Optional[StackLandPosition] = None
        self.spreader_pos: Optional[SpreaderPositionStatus] = None
        self.t0 = time.perf_counter()
        self._init_plc_subscriber()
        self._init_stack_land_position_subscriber()
        self._init_imu_subscriber()
        self._init_spreader_position_subscriber()
        
    def _init_plc_subscriber(self):
        plc_config: PlcConfig = self.plc_dao.get_by_id(35)
        cb_group = MutuallyExclusiveCallbackGroup()
        self.plc_subscriber = self.create_subscription(
            msg_type=PlcMsg,
            topic=plc_config.get_topic_str(),
            callback=self._plc_callback,
            qos_profile=qos_profile_sensor_data,
            callback_group=cb_group,
        )

    def _plc_callback(self, msg: PlcMsg):
        self.plc_info = plc_utils.ros_to_zmq(msg)
        
    def _init_stack_land_position_subscriber(self):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth = 1
        self.t = time.perf_counter()
        self.stack_land_position_subscriber = self.create_subscription(
            msg_type=StackLandDetMsg, 
            topic="/algl/StackLandDetMsg", 
            callback=self._stack_land_position_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )  
        
    def _stack_land_position_callback(self, msg: StackLandDetMsg):
        self.stack_land_pos = ros_to_msg_stackland(msg)

    def _init_imu_subscriber(self):
        cb_group = MutuallyExclusiveCallbackGroup()
        self.imu_subscriber = self.create_subscription(
            msg_type=ImuMsg,
            topic='/rtg/imu_topic_33',
            callback=self._imu_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

    def _imu_callback(self, msg:ImuMsg):
        t = time.perf_counter() - self.t0
        yaw = msg.yaw_deg
        global flag2
        if t < 30 and flag2:
            imu_result.append([t, yaw])
        elif t > 30 and flag2:
            save_list(vision_result, '/home/dnt/ws_ros2_rtg/src/rtg_device_debug_package/test/imu_result.pkl')
            flag2 = False
            print('t > 30')

    def _init_spreader_position_subscriber(self):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth = 1
        self.spreader_position_subscriber = self.create_subscription(
            msg_type=SpreaderPosMsg, 
            topic="/algl/SpreaderPosMsg", 
            callback=self._spreader_position_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )   

    def _spreader_position_callback(self, msg: SpreaderPosMsg):
        t = time.perf_counter() - self.t0
        self.spreader_pos = ros_to_msg_spreaderposition(msg)   
        global flag1     
        if t < 30 and flag1:
            vision_result.append([t, self.spreader_pos.spreader_zeta])
        elif t > 30 and flag1:
            save_list(vision_result, '/home/dnt/ws_ros2_rtg/src/rtg_device_debug_package/test/vision_result.pkl')
            flag1 = False
            print('t > 30')

def test_node_write():
    from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
    from rclpy import node
    rclpy.init(args=None)
    logger = node.get_logger("MsgWriteNode")
    _MsgWriteNode = MsgWriteNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(_MsgWriteNode)
    try:
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"gantry_position_node异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        _MsgWriteNode.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

