from py_common_package.system.event_bus import EventAbstract, EventBus
from rtg_common_package.data_objects.api_msg import (
    PlcRtgStatus,
    GantryPositionData,
    StackLandPosition,
    TruckLandPosition,
    SpreaderPositionStatus,
    SafetyDetectionResult,
    RtgViException,
)
from .data_objects.enums.api_enum import ApiMsgNameEnum
from typing import Optional, TypeVar, Generic

MsgT = TypeVar("MsgT")

Rtg_event_bus: EventBus = EventBus()


class MsgUpdateEvent(EventAbstract, Generic[MsgT]):
    def __init__(self, source, data: MsgT):
        super().__init__(source)
        self.data: MsgT = data


class PlcUpdateEvent(MsgUpdateEvent[Optional[PlcRtgStatus]]): 
    def __init__(self, source, data: Optional[PlcRtgStatus] = None):
        super().__init__(source, data)


class GantryPositionUpdateEvent(MsgUpdateEvent[GantryPositionData]): ...


class StackLandPositionUpdateEvent(MsgUpdateEvent[StackLandPosition]): ...


class TruckLandPositionUpdateEvent(MsgUpdateEvent[TruckLandPosition]): ...


class SpreaderPositionUpdateEvent(MsgUpdateEvent[SpreaderPositionStatus]): ...


class SafetyDetectionResultUpdateEvent(MsgUpdateEvent[Optional[SafetyDetectionResult]]): ...


class SafetyAlarmStatusUpdateEvent(MsgUpdateEvent[int]): ...


class RtgExceptionUpdateEvent(MsgUpdateEvent[RtgViException]): ...


class RepeatLandFeedbackEvent(MsgUpdateEvent[int]): ...


class RtgFeedBackEvent(EventAbstract):
    def __init__(self, source, msg_type: ApiMsgNameEnum, data):
        super().__init__(source)
        self.msg_type = msg_type
        self.data = data
