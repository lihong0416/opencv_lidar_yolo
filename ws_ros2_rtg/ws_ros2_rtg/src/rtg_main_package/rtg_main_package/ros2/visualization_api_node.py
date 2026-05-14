import traceback
from typing import Sequence, cast
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.subscription import Subscription
from rtg_algorithm_interfaces.msg import (
    SlotScanMsg,
    SpreaderPosMsg,
    GantryPosMsg,
    SafetyDetectMsg,
    AntiSmashMsg,
    TruckDetectMsg,
    TruckOcrMsg,
    TruckLandPos,
    BayScanMsg,
    ViStateMsg,
    GuidRes,
    GuidTask,
    TaskInfoMsg,
    ResetScanRes,
    StackLandDetMsg,
    SideSafetyMsg,
    RtgExceptionMsg,
    NodeHeartbeatMsg,
    SpreaderCollisionMsg,
    StackLandLaserDetMsg,
    PickContainerMsg,
    RecognizeResult,
    SafetyResObj,
    SpreaderCntrHeight,
    ImageData as RosImageData,
)
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
from rtg_common_package.data_objects.api_msg import (
    SpreaderPositionStatus,
    ObjectInfo,
    GantryPositionData,
    SafetyDetectionResult,
    ImageData,
    BayScanResult,
    SlotScanResult,
    RtgViException,
)
from rtg_dao_package.entity import PlcConfig
from rtg_dao_package.entity_manager import PlcDao
from rtg_common_package.data_objects.enums.rtg_enum import AreaCodeEnum
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from rclpy.publisher import Publisher
from rclpy.qos import qos_profile_sensor_data
from rtg_common_package.ros_utils import init_msg_subscriber, init_msg_publisher
from rtg_common_package.event import (
    Rtg_event_bus,
    SafetyDetectionResultUpdateEvent,
    RtgExceptionUpdateEvent,
    SafetyAlarmStatusUpdateEvent,
)
import copy
import time
from ..utils.vi.common_util import check_trolley_on_position

class VisualizationApiNode(Node):
    node_name = "rtg_vi_node"

    def __init__(self):
        super().__init__(self.node_name)
        self.subscriber_list: list[Subscription] = []
        self.plc_dao: PlcDao = PlcDao()
        plc_config: PlcConfig = self.plc_dao.get_by_id(35)

        init_msg_subscriber(self, PlcMsg, plc_config.get_topic_str() if plc_config else "/rtg/plc_topic_35", self._plc_callback)
        init_msg_subscriber(self, SpreaderPosMsg, "/algl/SpreaderPosMsg", self._spreader_position_callback)
        init_msg_subscriber(self, StackLandLaserDetMsg, "/algl/StackLandLaserDetMsg", self._stack_land_laser_callback)
        init_msg_subscriber(self, StackLandDetMsg, "/algl/StackLandDetMsg", self._stack_land_vision_callback)
        init_msg_subscriber(self, SpreaderCollisionMsg, "/algl/SpreaderCollisionMsg", self._spreader_collision_callback)
        init_msg_subscriber(self, GantryPosMsg, "/algl/GantryPosMsg", self._gantry_position_callback)
        init_msg_subscriber(self, SafetyDetectMsg, "/algl/GantryColDetMsg", lambda msg, t="/algl/GantryColDetMsg": self._safety_detect_callback(msg, t))
        init_msg_subscriber(self, SafetyDetectMsg, "/algl/SafetyDetectMsg", lambda msg, t="/algl/SafetyDetectMsg": self._safety_detect_callback(msg, t))
        init_msg_subscriber(self, TruckDetectMsg, "/algl/TruckDetectMsg", self._truck_detect_callback)
        init_msg_subscriber(self, AntiSmashMsg, "/algl/AntiSmashMsg", self._anti_smash_callback)
        init_msg_subscriber(self, TruckOcrMsg, "/algl/TruckOcrMsg", self._truck_ocr_callback)
        init_msg_subscriber(self, SpreaderCntrHeight, "/algl/SpreaderCntrHeight", self._spreader_cntr_height_callback)
        init_msg_subscriber(self, BayScanMsg, "/algl/BayScanMsg", self._bay_scan_callback)
        init_msg_subscriber(self, GuidRes, "/algl/GuidRes", self._guid_res_callback)
        init_msg_subscriber(self, SideSafetyMsg, "/algl/SideSafetyMsg", self._side_safety_callback)
        init_msg_subscriber(self, RtgExceptionMsg, "/algl/RtgExceptionMsg", self._rtg_exception_callback, qos=10)
        init_msg_subscriber(self, NodeHeartbeatMsg, "/algl/NodeHeartbeat", self._heartbeat_callback)
        init_msg_subscriber(self, PickContainerMsg, "/algl/PickContainerMsg", self._pick_container_pos_callback)

        self._truck_land_pos_publisher: Publisher = init_msg_publisher(self, TruckLandPos, "/algl/TruckLandPos", depth=qos_profile_sensor_data.depth)
        self._vi_state_publisher: Publisher = init_msg_publisher(self, ViStateMsg, "/algl/VistateMsg", depth=qos_profile_sensor_data.depth)
        self._guid_task_publisher: Publisher = init_msg_publisher(self, GuidTask, "/algl/GuidTask", qos=10)  # 确保消息不丢失
        self._task_info_publisher: Publisher = init_msg_publisher(self, TaskInfoMsg, "/algl/TaskInfoMsg", qos=10)  # 确保消息不丢失
        self._reset_scan_res_publisher: Publisher = init_msg_publisher(self, ResetScanRes, "/algl/ResetScanRes", qos=10)  # 确保消息不丢失

        self.bay_scan_result: BayScanResult | None = None
        self.bay_scan_msg: BayScanMsg | None = None

        self.plc_info: PlcMsg | None = None

        self.spreader_pos_info: SpreaderPositionStatus | None = None
        self.spreader_pos_msg: SpreaderPosMsg | None = None

        self.gantry_pos_info: GantryPositionData | None = None

        # 初始化识别状态
        self.truck_lane_human_alarm = 0
        self.stack_human_alarm = 0
        self.eRoom_outSide_human_alarm = 0
        self.safety_detect_info_list: list[SafetyDetectionResult] = [
            SafetyDetectionResult.Create_default(i + 1) for i in range(8)
        ]
        # 各个区域安全检测安全检测结果， 1=大车前左/2=大车前右/3=大车后左/
        # 4=大车后右/5=集卡车道/6=堆场箱区/7=电气房外侧/8=电气房内侧
        self.eRoom_outside_object_safety_detect_info = SafetyDetectionResult.Create_default(AreaCodeEnum.ELECTRICAL_ROOM_OUTSIDE)
        self.eRoom_outside_person_safety_detect_info = SafetyDetectionResult.Create_default(AreaCodeEnum.ELECTRICAL_ROOM_OUTSIDE)
        self.eRoom_inside_object_safety_detect_info = SafetyDetectionResult.Create_default(AreaCodeEnum.ELECTRICAL_ROOM_INSIDE)
        self.eRoom_inside_person_safety_detect_info = SafetyDetectionResult.Create_default(AreaCodeEnum.ELECTRICAL_ROOM_INSIDE)

        self.spreader_cntr_height: SpreaderCntrHeight | None = None 
        self.truck_ocr_msg: TruckOcrMsg | None = None
        self.container_damage: RecognizeResult | None = None
        self.container_door_direction: RecognizeResult | None = None
        self.container_lock: RecognizeResult | None = None
        self.pick_container_pos: PickContainerMsg | None = None

        self.c14_container_lock: RecognizeResult | None = None
        self.c15_container_lock: RecognizeResult | None = None
        self.c16_container_lock: RecognizeResult | None = None
        self.c17_container_lock: RecognizeResult | None = None

        self.front_locks_pos, self.truck_board_pos = [], []
        self.center_locks_pos = []

        self.truck_detect_msg: TruckDetectMsg | None = None

        self.anti_truck_lift: int = 0
        self.anti_truck_board_smash: int = 0

        # 车头防砸状态
        self.c14_side_cabin_smash: int = 0
        self.c15_side_cabin_smash: int = 0
        self.c16_side_cabin_smash: int = 0
        self.c17_side_cabin_smash: int = 0
        self.c22_top_cabin_smash: int = 0

        self.guid_res: GuidRes | None = None
        # todo 查表获取对应关系

        self.anti_truck_container_smash: int = 0
        self.anti_truck_board_smash: int = 0

        self.node_heartbeat_time = {}  # 记录各节点最后心跳时间
        self.heartbeat_check_interval = 1.0  # 心跳检测间隔（秒）
        self.heartbeat_timeout = 5.0  # 心跳超时阈值（秒）
        self.heartbeat_timer = None  # 心跳检测定时器
        self._init_heartbeat_timer()

        # region 防打保龄状态
        self.stack_container_collision_row_limit = 0
        self.stack_container_collision_row_stop = 0
        self.stack_container_collision_bay_limit = 0
        self.stack_container_collision_bay_stop = 0
        self.stack_container_collision_hoist_stop = 0  # 0=无，1=减速，2=停止，3=轻微减速
        # end region

        # 叠箱检测状态 0 -- NG ; 1 -- OK ; -1 -- 不检测
        self.stack_Land_state: int = -1
        self.vision_land_fault: int = 0  # 判断发生开底偏差 0-ok | 1-开底偏 | 2-叠箱偏
        self.trolley_on_position: bool = False
        self.current_row_index: int = 0
        self.need_renew_truck_detect: bool = False

    def _init_heartbeat_timer(self):
        """初始化心跳检测定时器"""
        cb_group = MutuallyExclusiveCallbackGroup()
        self.heartbeat_timer = self.create_timer(
            timer_period_sec=self.heartbeat_check_interval,
            callback=self._heartbeat_check_callback,
            callback_group=cb_group,
        )

    def _side_safety_callback(self, msg: SideSafetyMsg):
        # self.container_lock = msg.container_lock
        self.anti_truck_lift = msg.anti_truck_lift
        match msg.res_key:
            case "14":
                self.c14_side_cabin_smash = msg.anti_truck_canbin_smash
                self.c14_container_lock = msg.container_lock
            case "15":
                self.c15_side_cabin_smash = msg.anti_truck_canbin_smash
                self.c15_container_lock = msg.container_lock
            case "16":
                self.c16_side_cabin_smash = msg.anti_truck_canbin_smash
                self.c16_container_lock = msg.container_lock
            case "17":
                self.c17_side_cabin_smash = msg.anti_truck_canbin_smash
                self.c17_container_lock = msg.container_lock

        # 遍历四个相机的识别结果
        has_button_lock = False

        all_images = []
        max_confident = 0.0
        for item in [
            self.c14_container_lock,
            self.c15_container_lock,
            self.c16_container_lock,
            self.c17_container_lock,
        ]:
            if item is not None:
                if self.container_lock is None:
                    self.container_lock = item
                if item.result == "1":
                    has_button_lock = True
                    if item.images and len(item.images) > 0:
                        all_images.append(item.images[0])  # type: ignore
                    max_confident = max(max_confident, item.confident)
                    self.container_lock = copy.deepcopy(item)

        # FIXME 无论是哪个相机触发的，对于识别到的数据，需要将检测图片进行汇总，否则主控锁钮呈现结果图片，排序随机变化
        # FIXME 如果所有相机都未检测到结果，则清空结果
        # FIXME vi api在发送VI001消息时，如果吊具是开锁状态，container_lock也会被置为None
        # FIXME 上述 [c14-C17]_container_lock相关数据清除依赖于ros消息回调触发
        if (has_button_lock == False) and (self.container_lock is not None):
            self.container_lock.result = "0"
            self.container_lock.state = 0
            self.container_lock.confident = 0.0
            self.container_lock.images = []
        elif self.container_lock is not None:
            self.container_lock.confident = max_confident
            self.container_lock.images = all_images

        if msg.anti_truck_canbin_smash == 1:
            Rtg_event_bus.send(SafetyAlarmStatusUpdateEvent(self, 1))
            self._logger.warning(f"{msg.res_key} anti_truck_canbin_smash={msg.anti_truck_canbin_smash}")
        # self.anti_truck_board_smash = msg.anti_truck_board_smash

    def _pick_container_pos_callback(self, msg:PickContainerMsg):
        self.pick_container_pos = msg

    def _guid_res_callback(self, msg: GuidRes):
        self.guid_res = msg

    def _spreader_cntr_height_callback(self, msg: SpreaderCntrHeight):
        self.spreader_cntr_height = msg

    def _truck_ocr_callback(self, msg: TruckOcrMsg):
        self.truck_ocr_msg = msg

    def _spreader_position_callback(self, msg: SpreaderPosMsg):
        try:
            # msg.lidar_hoist_height_not_equal = 1
            self.spreader_pos_msg = msg
        except:
            self._logger.warning(traceback.format_exc())

    def _stack_land_laser_callback(self, msg: StackLandLaserDetMsg):
        self.stack_Land_state = msg.land_state

    def _stack_land_vision_callback(self, msg: StackLandDetMsg):
        self.vision_land_fault = msg.vision_land_fault

    def _spreader_collision_callback(self, msg: SpreaderCollisionMsg):
        try:
            self.stack_container_collision_row_limit = msg.stack_container_collision_row_limit
            self.stack_container_collision_row_stop = msg.stack_container_collision_row_stop
            self.stack_container_collision_bay_limit = msg.stack_container_collision_bay_limit
            self.stack_container_collision_bay_stop = msg.stack_container_collision_bay_stop
            self.stack_container_collision_hoist_stop = msg.stack_container_collision_hoist_stop

            if any((
                self.stack_container_collision_row_limit,
                self.stack_container_collision_row_stop,
                self.stack_container_collision_bay_limit,
                self.stack_container_collision_bay_stop,
                self.stack_container_collision_hoist_stop
            )):
                Rtg_event_bus.send(SafetyAlarmStatusUpdateEvent(self, 1))
        except:
            self._logger.warning(traceback.format_exc())

    def _gantry_position_callback(self, msg: GantryPosMsg):
        # print(msg)
        self.gantry_pos_info = GantryPositionData(
            block=msg.block,
            bay_no=msg.bay_no,
            bay_size=msg.bay_size,
            gantry_pos=msg.gantry_pos,
            gps_position=list(msg.gps_position),
            gantry_deviation=msg.gantry_deviation,
            gantry_angle=msg.gantry_angle,
            gps_state=msg.gps_state,
            bay_on_position=msg.bay_on_position,
            in_auto_alignment_range=msg.in_auto_alignment_range,
            on_position_distance_1=msg.on_position_distance_1,
            on_position_distance_2=msg.on_position_distance_2,
            gantry_left_deviation=msg.gantry_left_deviation,
            gantry_right_deviation=msg.gantry_right_deviation,
            auto_steering_permit=msg.auto_steering_permit,
            vision_offset=msg.vision_offset,
            vision_pos_state=msg.vision_pos_state,
            vision_deviation1=msg.vision_deviation1,
            vision_deviation2=msg.vision_deviation2,
        )

    def _plc_callback(self, msg: PlcMsg):
        self.plc_info = msg
        self.current_row_index, self.trolley_on_position = check_trolley_on_position(msg)

    def _anti_smash_callback(self, msg: AntiSmashMsg):
        self.anti_truck_board_smash = msg.anti_truck_board_smash
        self.anti_truck_container_smash = msg.anti_truck_container_smash
        # if self.anti_truck_board_smash == 1:
        #     self._logger.warning(f"anti_truck_board_smash = {self.anti_truck_board_smash}")
        Rtg_event_bus.send(SafetyDetectionResultUpdateEvent(self, None))

    def _safety_detect_callback(self, msg: SafetyDetectMsg, topic_name: str):
        if msg.area_code == -1:
            return

        msg_obj_list = cast(Sequence[SafetyResObj], msg.object_list)
        obj_lst = [
            ObjectInfo(
                object_type=obj.object_type,
                position_x=obj.position_x,
                position_y=obj.position_y,
                confidence=obj.confidence,
                in_zone1=obj.in_zone1,
                in_zone2=obj.in_zone2,
            )
            for obj in msg_obj_list
        ]

        # 处理图像数据
        msg_obj_list = cast(Sequence[RosImageData], msg.images)
        images_data = [
            ImageData(image=img_msg.image, datetime=img_msg.datetime) 
            for img_msg in msg_obj_list
        ]

        safety_detect_info = SafetyDetectionResult(
            area_code=msg.area_code,
            cam_code_list=list(msg.cam_code_list),
            has_object=msg.has_object,
            has_person=msg.has_person,
            object_distance=msg.object_distance,
            # TODO 拆分距离数据来源
            object_distance_camera=msg.object_distance_camera,
            object_distance_lidar=msg.object_distance_lidar,
            object_list=obj_lst,
            state=1,  # TODO 故障相关逻辑
            images=images_data if images_data else None,
        )

        # 区域编号 1=大车前左 2=大车前右 3=大车后左 4=大车后右 （电气房侧面向动力房侧）5=集卡车道 6=箱区 7=电气房外侧
        area_code = AreaCodeEnum(msg.area_code)
        if area_code == AreaCodeEnum.STACK:
            self.stack_human_alarm = 1 if msg.has_person else 0

        if area_code == AreaCodeEnum.LANE:
            self.truck_lane_human_alarm = 1 if msg.has_person else 0
        
        self.safety_detect_info_list[area_code.to_index()] = safety_detect_info

        if area_code == AreaCodeEnum.ELECTRICAL_ROOM_OUTSIDE:
            match topic_name:
                case "/algl/GantryColDetMsg":
                    self.eRoom_outside_object_safety_detect_info = safety_detect_info
                case _:
                    self.eRoom_outside_person_safety_detect_info = safety_detect_info
            merge_safety_detect_info =  self._merge_eroom_safety_detect_info(self.eRoom_outside_object_safety_detect_info, self.eRoom_outside_person_safety_detect_info)
            self.safety_detect_info_list[area_code.to_index()] = merge_safety_detect_info

        if area_code == AreaCodeEnum.ELECTRICAL_ROOM_INSIDE:
            match topic_name:
                case "/algl/GantryColDetMsg":
                    self.eRoom_inside_object_safety_detect_info = safety_detect_info
                case _:
                    self.eRoom_inside_person_safety_detect_info = safety_detect_info
            merge_safety_detect_info =  self._merge_eroom_safety_detect_info(self.eRoom_inside_object_safety_detect_info, self.eRoom_inside_person_safety_detect_info)
            self.safety_detect_info_list[area_code.to_index()] = merge_safety_detect_info

        # 消息更新事件发送给api
        Rtg_event_bus.send(SafetyDetectionResultUpdateEvent(self, safety_detect_info))

    def _merge_eroom_safety_detect_info(self, object_res:SafetyDetectionResult, person_res:SafetyDetectionResult):
        merge_safety_detect_info = SafetyDetectionResult(
            area_code = object_res.area_code,
            cam_code_list = object_res.cam_code_list + person_res.cam_code_list,
            has_object = (object_res.has_object or person_res.has_object),
            has_person = (object_res.has_person or person_res.has_person),
            object_distance = min(object_res.object_distance, person_res.object_distance),
            # TODO 增加数据来源区分
            object_distance_camera=min(object_res.object_distance, person_res.object_distance),
            object_distance_lidar=min(object_res.object_distance, person_res.object_distance),
            object_list = object_res.object_list + person_res.object_list,
            state = 1,  
            images = None,
        )
        if object_res.images:
            merge_safety_detect_info.images = object_res.images
        if person_res.images:
            if merge_safety_detect_info.images:
                merge_safety_detect_info.images.extend(person_res.images)
            else:
                merge_safety_detect_info.images = person_res.images
        return merge_safety_detect_info


    def _truck_detect_callback(self, msg: TruckDetectMsg):
        self.need_renew_truck_detect = True
        self.truck_detect_msg = msg
        self.c22_top_cabin_smash = msg.anti_truck_cabin_smash

    def _bay_scan_callback(self, msg: BayScanMsg):
        self.bay_scan_msg = msg
        _bay_profile: list[SlotScanResult] = []
        msg_bay_profile = cast(Sequence[SlotScanMsg], msg.bay_profile)
        for item in msg_bay_profile:
            _bay_profile.append(
                SlotScanResult(
                    row_index=int(item.row_index),
                    container_size=str(item.container_size),
                    tier=int(item.tier),
                    target_object_height=float(item.target_object_height),
                    adjacent_left_object_height=float(item.adjacent_left_object_height),
                    adjacent_right_object_height=float(item.adjacent_right_object_height),
                    container_pos=[item.container_pos[0], item.container_pos[1], item.container_pos[2]],
                    top_container_detect_state=int(item.top_container_detect_state),
                    top_container_type=int(item.top_container_type),
                    state=int(item.state),
                    conflict_state=int(item.conflict_state),
                    conflict_height=float(item.conflict_height),
                )
            )

        self.bay_scan_result = BayScanResult(
            bay_no=msg.bay_no,
            gantry_pos=msg.gantry_pos,
            block=msg.block,
            top_object_height=msg.top_object_height,
            adjacent_top_object_height=msg.top_object_height,
            bay_size=msg.bay_size,
            bay_profile=_bay_profile,
        )
        # print(self.bay_scan_result)

    def _rtg_exception_callback(self, msg: RtgExceptionMsg):
        """
        RTG异常消息回调处理 转发给API层处理

        Args:
            msg: 异常消息
        """
        vi_except = RtgViException(
            exception_code=msg.exception_code,
            detail=msg.detail,
            happen_time=msg.happen_time,
            has_solved=msg.has_solved,
            solve_time=msg.solve_time if msg.has_solved else 0,
        )
        # print(self.rtg_excep)
        Rtg_event_bus.send(RtgExceptionUpdateEvent(self, vi_except))

    def _heartbeat_callback(self, msg: NodeHeartbeatMsg):
        """心跳消息回调处理"""
        try:
            node_name = msg.node_name
            current_time = time.time()

            # 更新节点心跳时间
            self.node_heartbeat_time[node_name] = current_time

        except Exception as e:
            self.get_logger().error(f"处理心跳消息失败: {e}")

    def _heartbeat_check_callback(self):
        """心跳检测定时器回调"""
        try:
            current_time = time.time()

            # 检查所有已注册的节点
            for node_name, last_heartbeat_time in list(self.node_heartbeat_time.items()):
                time_since_last = current_time - last_heartbeat_time

                if time_since_last > self.heartbeat_timeout:
                    # 节点超时，上报异常
                    last_time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(last_heartbeat_time))
                    rtg_excep = RtgViException(
                        exception_code=ExceptionCodeEnum.E208.value,
                        detail=f"节点{node_name}心跳超时，最后心跳时间: {last_time_str}",
                        happen_time=int(time.time()),
                        has_solved=False,
                        solve_time=0,
                    )

                    # 测试暂时禁用
                    # Rtg_event_bus.send(RtgExceptionUpdateEvent(self, rtg_excep))

        except Exception as e:
            self.get_logger().error(f"心跳检测回调执行失败: {e}")
