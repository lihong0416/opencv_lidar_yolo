from enum import Enum, auto

from zmq import IntEnum


class RtgActionStatusEnum(Enum):
    RECEIVED = "received"
    RUNNING = "running"
    REJECT = "reject"
    ABORT = "abort"
    COMPLETE = "complete"
    FAIL = "fail"

class RtgMoveStepEnum(Enum):
    GANTRY_MOVING = "gantry_moving"
    """大车移动"""
    GANTRY_ARRIVE = "gantry_arrive"
    """大车到位"""
    GANTRY_ADJUSTING = "gantry_adjusting"
    """大车调整"""
    TROLLEY_MOVING = "trolley_moving"
    """小车移动"""
    TROLLEY_ARRIVE = "trolley_arrive"
    """小车到位"""
    TROLLEY_ADJUSTING = "trolley_adjusting"
    """小车调整"""
    HOIST_ARRIVE = "hoist_arrive"
    """起升到位"""
    HOIST_LOWERING = "hoist_lowering"
    """起升向下"""
    HOIST_LIFTING = "hoist_lifting"
    """起升向上"""
    PICKING = "picking"
    """抓箱中"""
    LANDING = "landing"
    """放箱中"""
    REPEAT_LANDING = "repeat_landing"
    """二次放箱中"""
    PICK_COMPLETE = "pick_complete"
    """抓箱完成"""
    DROP_COMPLETE = "drop_complete"
    """放箱完成"""
    WAITING_CPS = "waiting_cps"
    """等待集卡到位"""
    WAITING_CONFIRM = "waiting_confirm"
    """等待远控确认"""


class WorkStateEnum(Enum):
    NORMAL = "normal"
    DEBUG = "debug"
    FAULT = "fault"


class SpreaderSizeEnum(Enum):
    SIZE_20 = "20f"
    SIZE_40 = "40f"
    SIZE_45 = "45f"
    SIZE_D_20 = "D20f"


class ActionTypeEnum(IntEnum):
    PARK = 1
    PICK = 2
    LAND = 3


class ActionModeEnum(Enum):
    AUTO = "auto"
    """全自动"""
    SEMI_AUTO = "semiAuto"
    """半自动"""
    MANUAL = "manual"
    """手动"""
    SUPERVISE = "supervise"
    """监控自动"""

class PositionTypeEnum(IntEnum):
    CY = 1
    """箱区"""
    CT = 2
    """"集卡"""
    CTWA = 3
    """集卡等待位"""

class CtrlCommandEnum(Enum):
    """控制指令枚举，对应PLC接口字段"""
    TROLLEY_VEL = "trolley_velocity"
    HOIST_VEL = "hoist_velocity"
    TWIST_LOCK = "twist_lock"
    FLIPPER = "flipper"
    FLIPPER_SINGLE = "flipper_single"
    SPREADER_SIZE = "spreader_size"
    SPREADER_ACTION = "spreader_action"
    SPREADER_HOME = "spreader_home"
    CONTROL_SWITCH = "control_switch"
    SPREADER_SWITCH = "spreader_switch"
    FLIPPER_MULTI = "flipper_multi"
    GANTRY_VEL_1 = "gantry_velocity_1"
    GANTRY_VEL_2 = "gantry_velocity_2"
    GANTRY_VEL_3 = "gantry_velocity_3"
    GANTRY_VEL_4 = "gantry_velocity_4"
    AUTO_STEERING = "auto_steering"
    STEERING_FRONT = "steering_front"
    STEERING_BACK = "steering_back"
    LIGHT_CONTROL = "light_control"
    RESET_GANTRY_POS = "reset_gantry_pos"
    HOIST_CMD = "hoist_cmd"
    SKEW_TARGET_POS = "skew_target_pos"
    GANTRY_TENSION_CMD = "gantry_tension_cmd"

class HoistCmdEnum(Enum):
    """ 起升conmand枚举类 """
    STOP = 0
    LIFT = 1
    DOWN = 2

class SpreaderActionEnum(Enum):
    """吊具动作枚举"""
    LEFT_START = 11
    LEFT_STOP = 10
    RIGHT_START = 21
    RIGHT_STOP = 20
    FRONT_START = 31
    FRONT_STOP = 30
    BACK_START = 41
    BACK_STOP = 40
    LEFT_TILT_START = 51
    LEFT_TILT_STOP = 50
    RIGHT_TILT_START = 61
    RIGHT_TILT_STOP = 60

class CtrlExceptionCodeEnum(Enum):
    TEST_EXCEP_CODE = "E101"
    # TODO 补全定义

class ContainerSize(IntEnum):
    SIZE_20 = 20
    SIZE_40 = 40
    SIZE_50 = 45

class LandingType(IntEnum):
    LAND = 1
    STACK = 2
    LOAD = 3
    PICK = 4

class AutoSteeringFSMStateEnum(Enum):
    POSITIVE_YAWING = auto()
    STRAIGHT = auto()
    NEGATIVE_YAWING = auto()

class AreaCodeEnum(IntEnum):
    FRONT_LEFT = 1
    FRONT_RIGHT = 2
    REAR_LEFT = 3
    REAR_RIGHT = 4
    LANE = 5
    STACK = 6
    ELECTRICAL_ROOM_OUTSIDE = 7
    ELECTRICAL_ROOM_INSIDE = 8
    
    def to_index(self):
        return int(self) - 1