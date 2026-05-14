from rclpy.node import Node
from rclpy.publisher import Publisher
from rtg_common_package.data_objects.api_msg import ObjectInfo
from sensor_device_interfaces.msg import PlcMsg 
from rtg_algorithm_interfaces.msg import (GantryPosMsg, StackLandDetMsg, TruckLandPos, 
                                          SpreaderPosMsg, SafetyDetectMsg, ExecStatusMsg,
                                          BayScanMsg, GantryVisionTriggerMsg, StackLandLaserDetMsg)
from rtg_common_package.event import (Rtg_event_bus, PlcUpdateEvent,)
import time
from rtg_common_package.ros_utils import init_msg_subscriber, init_msg_publisher

class RosMsgCtx:
    plc_info_msg: PlcMsg|None = None    # plc消息
    gantry_pos_msg: GantryPosMsg|None = None # 大车定位消息
    stack_land_vision_msg: StackLandDetMsg|None = None # 堆场着箱消息
    stack_land_laser_msg: StackLandLaserDetMsg|None = None
    truck_land_pos_msg: TruckLandPos|None = None    # 集卡着箱消息
    spreader_pos_msg: SpreaderPosMsg|None = None    # 吊具定位消息
    bay_scan_msg: BayScanMsg|None = None # 堆场扫描消息

class GantryColState:
    # 0: 正常 / 1: 减速 / 2: 停止
    area1_state: int = 0 # 前左
    area2_state: int = 0 # 前右
    area3_state: int = 0 # 后左
    area4_state: int = 0 # 后右
    area5_state: int = 0 # 堆场区域
    area6_state: int = 0 # 箱区
    area7_state: int = 0 # 电气房外侧
    area8_state: int = 0 # 电气房内侧
    map_area_code = {
        1: area1_state,
        2: area2_state,
        3: area3_state,
        4: area4_state,
        5: area5_state,
        6: area6_state,
        7: area7_state,
        8: area8_state,
    }

    def _check_gantry_left(self, ):
        slow, stop = False, False
        # 1前左/3后左
        if (self.map_area_code[1] == 0) and (self.map_area_code[3] == 0) and (self.map_area_code[7] == 0) and (self.map_area_code[8] == 0):
            slow, stop = False, False
        if (self.map_area_code[1] == 1) or (self.map_area_code[3] == 1):
            slow = True
        if (self.map_area_code[1] == 2) or (self.map_area_code[3] == 2) or (self.map_area_code[7] == 2) or (self.map_area_code[8] == 2):
            slow, stop = True, True        
        return slow, stop

    def _check_gantry_right(self, ):
        slow, stop = False, False
        # 2前右/4后右
        if (self.map_area_code[2] == 0) and (self.map_area_code[4] == 0) and (self.map_area_code[7] == 0) and (self.map_area_code[8] == 0):
            slow, stop = False, False
        if (self.map_area_code[2] == 1) or (self.map_area_code[4] == 1):
            slow = True
        if (self.map_area_code[2] == 2) or (self.map_area_code[4] == 2) or (self.map_area_code[7] == 2) or (self.map_area_code[8] == 2):
            slow, stop = True, True        
        return slow, stop
    

class ControllerApiNode(Node):
    node_name = "rtg_ct_node"
    def __init__(self):
        super().__init__(self.node_name)
        self.ros_msg_ctx = RosMsgCtx()
        init_msg_subscriber(self, msg_type=PlcMsg, topic="/rtg/plc_topic_35", cb=self._plc_callback, )
        init_msg_subscriber(self, msg_type=GantryPosMsg, topic="/algl/GantryPosMsg", cb=self._gantry_position_callback, )
        init_msg_subscriber(self, msg_type=SpreaderPosMsg, topic="/algl/SpreaderPosMsg", cb=self._spreader_position_callback, )
        init_msg_subscriber(self, msg_type=StackLandDetMsg, topic="/algl/StackLandDetMsg", cb=self._stack_land_position_callback, )
        init_msg_subscriber(self, msg_type=StackLandLaserDetMsg, topic="/algl/StackLandLaserDetMsg", cb=self._stack_land_laser_callback, )
        init_msg_subscriber(self, msg_type=BayScanMsg, topic="/algl/BayScanMsg", cb=self._stack_scan_callback, depth=10)
        init_msg_subscriber(self, msg_type=TruckLandPos, topic="/algl/TruckLandPos", cb=self._truck_land_position_callback, )
        init_msg_subscriber(self, msg_type=SafetyDetectMsg, topic="/algl/GantryColDetMsg", cb=self._safty_detect_callback, )

        # 转发任务执行状态
        self.task_state_publisher: Publisher = init_msg_publisher(self, msg_type=ExecStatusMsg, topic="/rtg/task_exec_status", qos=2)
        self.vision_trigger_publisher: Publisher = init_msg_publisher(self, msg_type=GantryVisionTriggerMsg, topic="/rtg/gantry_vision_trigger", qos=2)

        # TODO check lasttime
        self.last_plc_receive_time = time.perf_counter()
        self.last_gantry_receive_time = time.perf_counter()
        # 大车左右减速 / 停止
        self.gantry_col_state = GantryColState()
        self.gantry_right_stop, self.gantry_left_stop = False, False
        self.gantry_right_slow, self.gantry_left_slow = False, False

    def _plc_callback(self, msg: PlcMsg):
        self.ros_msg_ctx.plc_info_msg = msg
        Rtg_event_bus.send(PlcUpdateEvent(self, ))

    def _gantry_position_callback(self, msg: GantryPosMsg):
        self.ros_msg_ctx.gantry_pos_msg = msg

    def _stack_land_position_callback(self, msg: StackLandDetMsg):
        self.ros_msg_ctx.stack_land_vision_msg = msg  

    def _stack_land_laser_callback(self, msg: StackLandLaserDetMsg):
        self.ros_msg_ctx.stack_land_laser_msg = msg

    def _truck_land_position_callback(self, msg: TruckLandPos):
        self.ros_msg_ctx.truck_land_pos_msg = msg

    def _spreader_position_callback(self, msg: SpreaderPosMsg):
        self.ros_msg_ctx.spreader_pos_msg = msg
        
    def _safty_detect_callback(self, msg:SafetyDetectMsg):
        obj_lst = []
        for i in list(msg.object_list):
            obj_lst.append(ObjectInfo(
                object_type=i.object_type,
                position_x=i.position_x,
                position_y=i.position_y,
                confidence=i.confidence,
                in_zone1=i.in_zone1,
                in_zone2=i.in_zone2
            ))

        self.gantry_col_state.map_area_code[int(msg.area_code)] = 0
        if msg.object_distance < 16:
            self.gantry_col_state.map_area_code[int(msg.area_code)] = 1
        if msg.object_distance < 5.5:
            self.gantry_col_state.map_area_code[int(msg.area_code)] = 2
        self.gantry_left_slow, self.gantry_left_stop = self.gantry_col_state._check_gantry_left()
        self.gantry_right_slow, self.gantry_right_stop = self.gantry_col_state._check_gantry_right()
        
        # print(f"left: {self.gantry_left_slow} - {self.gantry_left_stop} - right: {self.gantry_right_slow} - {self.gantry_right_stop}")
        # print(self.gantry_col_state.map_area_code)

    def _stack_scan_callback(self, msg: BayScanMsg):
        self.ros_msg_ctx.bay_scan_msg = msg