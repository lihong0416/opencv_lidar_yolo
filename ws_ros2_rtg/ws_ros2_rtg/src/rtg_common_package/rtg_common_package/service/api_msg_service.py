from concurrent.futures import Future
import threading
from types import MappingProxyType

from py_common_package.dynamic_thread_pool import CustomDynamicThreadPool
from ..data_objects.api_msg import *
from py_common_package.meta_class import Singleton
from ..data_objects.enums.api_enum import ApiMsgNameEnum
from py_common_package.system.collections import ThreadSafeDict
from ..loggers.db_logger import ApiMsgRecorder, Db_logger
from ..constants import CONTROLLER_PREFIX, MAIN_CONTROLLER_PREFIX, VISUALIZATION_PREFIX

msg_data_type_dict = MappingProxyType(
    {
        ApiMsgNameEnum.MC001: PlcRtgStatus,
        ApiMsgNameEnum.MC101: RtgAction,
        ApiMsgNameEnum.MC102: StopRtg,
        ApiMsgNameEnum.MC104: WorkMode,
        ApiMsgNameEnum.MC105: None,
        ApiMsgNameEnum.MC113: WorkArea,
        ApiMsgNameEnum.MC114: ForceGuide,
        ApiMsgNameEnum.MC115: MonitorConfirm,
        ApiMsgNameEnum.MC116: AutoAlignment,
        ApiMsgNameEnum.MC201: None,
        ApiMsgNameEnum.MC202: QueryTruckLaneResult,
        ApiMsgNameEnum.MC203: StartTruckRecognition,
        ApiMsgNameEnum.MC204: EndTruckRecognition,
        ApiMsgNameEnum.MC301: GuideMission,
        ApiMsgNameEnum.MC302: EndGuideMission,
        ApiMsgNameEnum.MC303: QueryGuideStatus,
        ApiMsgNameEnum.MC304: QueryTruckContainerPosition,
        ApiMsgNameEnum.MC306: list[AreaSafetyConfig],
        ApiMsgNameEnum.MC308: None,
        ApiMsgNameEnum.MC309: None,
        ApiMsgNameEnum.MC310: TaskInfo,
        ApiMsgNameEnum.MC311: None,
        ApiMsgNameEnum.CT000: Heartbeat,
        ApiMsgNameEnum.CT001: CmdSet,
        ApiMsgNameEnum.CT002: ActionStatus,
        ApiMsgNameEnum.CT003: ModeSwitchRequest,
        ApiMsgNameEnum.CT004: ControlModuleStatus,
        ApiMsgNameEnum.CT007: RtgCtException,
        ApiMsgNameEnum.VI000: Heartbeat,
        ApiMsgNameEnum.VI001: list[ContainerRecognizeResult],
        ApiMsgNameEnum.VI002: TruckRecognizeResult,
        ApiMsgNameEnum.VI003: RtgViException,
        ApiMsgNameEnum.VI004: SpreaderPositionStatus,
        ApiMsgNameEnum.VI007: list[GuideStatus],
        ApiMsgNameEnum.VI008: TruckContainerPosition,
        ApiMsgNameEnum.VI009: SafetyDetectionResult,
        ApiMsgNameEnum.VI012: BayScanResult,
        ApiMsgNameEnum.VI013: GantryPositionData,
        ApiMsgNameEnum.VI014: list[SafetyConfig],
        ApiMsgNameEnum.VI015: SafetyAlarmStatus,
    }
)


def Api_msg_deserialize(msg_json: str):
    base_msg = ApiMsg.model_validate_json(msg_json)
    if base_msg.msg_name in msg_data_type_dict.keys():
        msg_data_type = msg_data_type_dict[base_msg.msg_name]
        msg = ApiMsg[msg_data_type].model_validate_json(msg_json)
        return msg
    else:
        raise ValueError(f"Invalid msg name: {base_msg.msg_name}, msg_json: {msg_json}")


class ApiMsgCache(metaclass=Singleton):
    def __init__(self):
        self.msg_recorder = ApiMsgRecorder()
        self.mc_safe_dict = ThreadSafeDict[ApiMsgNameEnum, Optional[ApiMsg]]()
        self.ct_safe_dict = ThreadSafeDict[ApiMsgNameEnum, Optional[ApiMsg]]()
        self.vi_safe_dict = ThreadSafeDict[ApiMsgNameEnum, Optional[ApiMsg]]()

        for name in ApiMsgNameEnum:
            if name.name.startswith(MAIN_CONTROLLER_PREFIX):
                self.mc_safe_dict.set(name, None)
            elif name.name.startswith(CONTROLLER_PREFIX):
                self.ct_safe_dict.set(name, None)
            elif name.name.startswith(VISUALIZATION_PREFIX):
                self.vi_safe_dict.set(name, None)

    def set_vi_msg(self, msg: ApiMsg) -> None:
        if msg.msg_name in self.vi_safe_dict:
            self.vi_safe_dict.set(msg.msg_name, msg)
            self.msg_recorder.emit(msg)
        else:
            raise ValueError(f"Invalid msg name: {msg.msg_name}")

    def set_mc_msg(self, msg: ApiMsg) -> None:
        if msg.msg_name in self.mc_safe_dict:
            self.mc_safe_dict.set(msg.msg_name, msg)
            self.msg_recorder.emit(msg)
        else:
            raise ValueError(f"Invalid msg name: {msg.msg_name}")

    def set_ct_msg(self, msg: ApiMsg) -> None:
        if msg.msg_name in self.ct_safe_dict:
            self.ct_safe_dict.set(msg.msg_name, msg)
            self.msg_recorder.emit(msg)
        else:
            raise ValueError(f"Invalid msg name: {msg.msg_name}")

    def get_vi_msg(self, name: ApiMsgNameEnum) -> ApiMsg | None:
        return self.vi_safe_dict.get(name)

    def get_mc_msg(self, name: ApiMsgNameEnum) -> ApiMsg | None:
        return self.mc_safe_dict.get(name)

    def get_ct_msg(self, name: ApiMsgNameEnum) -> ApiMsg | None:
        return self.ct_safe_dict.get(name)

    def set_msg(self, msg: ApiMsg) -> None:
        if msg.msg_name.name.startswith(MAIN_CONTROLLER_PREFIX):
            self.set_mc_msg(msg)
        elif msg.msg_name.name.startswith(CONTROLLER_PREFIX):
            self.set_ct_msg(msg)
        elif msg.msg_name.name.startswith(VISUALIZATION_PREFIX):
            self.set_vi_msg(msg)
        else:
            raise ValueError(f"Invalid msg: {msg.msg_name}, msg_json: {msg}")

    def get_msg(self, name: ApiMsgNameEnum) -> ApiMsg | None:
        if name.name.startswith(MAIN_CONTROLLER_PREFIX):
            return self.get_mc_msg(name)
        elif name.name.startswith(CONTROLLER_PREFIX):
            return self.get_ct_msg(name)
        elif name.name.startswith(VISUALIZATION_PREFIX):
            return self.get_vi_msg(name)
        else:
            raise ValueError(f"Invalid msg_name: {name}")


TASK_REGISTRY = {}


def ZmqTask(name: ApiMsgNameEnum):
    """
    装饰器：注册任务以及期望的消息数据类型
    :param name: 任务名称
    """

    def decorator(func):
        TASK_REGISTRY[name] = func  # 注册任务和参数模型
        return func

    return decorator


class ApiMsgDispatcher(metaclass=Singleton):
    def __init__(self):
        self.tasks = TASK_REGISTRY
        self.api_msg_cache: ApiMsgCache = ApiMsgCache()
        self.work_thread_pool = CustomDynamicThreadPool(
            max_threads=32,
            max_queue=64,
            idle_timeout=0.02,
            default_callback=self._future_done_callback,
            on_block=self._on_block_callback,
        )

    def dispatch(self, msg_json: str, work_instance: object):
        try:
            msg = Api_msg_deserialize(msg_json)

            self.api_msg_cache.set_msg(msg)

            if msg.msg_name not in self.tasks.keys():
                # TODO: do something
                return

            method = self.tasks[msg.msg_name]
            bound_method = method.__get__(work_instance, work_instance.__class__)
            self.work_thread_pool.submit(bound_method, msg)
            # print(f"work_queue: {self.work_thread_pool._work_queue.qsize()}, threads: {len(self.work_thread_pool._threads)}")

        except Exception as e:
            Db_logger.error(f"ApiMsgDispatcher dispatch error: {e}, \nsource msg: {msg_json}")

    def _future_done_callback(self, fut: Future):
        task_thread = threading.current_thread().name
        if fut.cancelled():
            Db_logger.warning(f"[ApiMsgDispatcher] 任务被取消 (线程={task_thread})")
        elif (exc := fut.exception()) is not None:
            Db_logger.error(f"[ApiMsgDispatcher] 异常: {exc!r} (线程={task_thread})")

    def _on_block_callback(self, wait_time: float, dropped: bool, func_name: str):
        if dropped:
            Db_logger.warning(f"[ApiMsgDispatcher] 队列已满，任务被丢弃！ (函数={func_name})")
        else:
            Db_logger.warning(f"[ApiMsgDispatcher] 队列阻塞中... 已等待 {wait_time:.2f}s (函数={func_name})")