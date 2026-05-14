import functools
import time
from dataclasses import dataclass, field
from typing import Optional, Callable, Any
from enum import Enum

from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import qos_profile_sensor_data

from rtg_dao_package.enums import DeviceTypeEnum
from std_msgs.msg import Header
from rtg_algorithm_interfaces.msg import RtgExceptionMsg, NodeHeartbeatMsg
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
from py_common_package.system.collections import ThreadSafeDict


# ===========================================================
# 常量定义
# ===========================================================
DEFAULT_EXCEPTION_TOPIC = "/algl/RtgExceptionMsg"
DEFAULT_NODE_HEARTBEAT_TOPIC = "/algl/NodeHeartbeat"

DEFAULT_HEARTBEAT_INTERVAL = 1.0
DEFAULT_HEARTBEAT_TIMEOUT = 5.0
DEFAULT_CONSECUTIVE_FAILURE_THRESHOLD = 5
DEFAULT_EXEC_TIMEOUT = 5.0
DEFAULT_MAX_EXEC_TIMEOUT = 10.0
DEFAULT_CONNECT_TIMEOUT = 30.0
DEFAULT_REPORT_COOLDOWN = 10.0


# ===========================================================
# 状态枚举
# ===========================================================
class DeviceHealth(Enum):
    UNKNOWN = "unknown"
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"

class ExceptionState(Enum):
    CONNECT = "connect timeout"
    EXEC = "exec timeout"
    EMPTY = "empty frames"




# ===========================================================
# 设备信息结构
# ===========================================================
@dataclass
class DeviceStatus:
    id: int
    name: str
    type: DeviceTypeEnum
    exception_code: Optional[ExceptionCodeEnum]
    last_heartbeat: float = field(init=False)
    last_callback_end: float = field(init=False)
    status: DeviceHealth = DeviceHealth.UNKNOWN
    last_failure_state: Optional[ExceptionState] = None
    last_report_time: float = 0.0
    consecutive_timeout_failures: int = 0
    consecutive_timeout_threshold: int = DEFAULT_CONSECUTIVE_FAILURE_THRESHOLD
    heartbeat_timeout: float = DEFAULT_HEARTBEAT_TIMEOUT
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT
    max_exec_timeout: float = DEFAULT_MAX_EXEC_TIMEOUT
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT

    def __post_init__(self):
        now = time.time()
        self.last_heartbeat = now
        self.last_callback_end = now


# ===========================================================
# ExceptionReporter 主类
# ===========================================================
class ExceptionReporter:
    """支持装饰器的高级异常与心跳上报工具"""

    def __init__(
        self,
        node: Node,
        exception_publisher: Publisher,
        heartbeat_check_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
        heartbeat_timeout_threshold: float = DEFAULT_HEARTBEAT_TIMEOUT,
        enable_node_exit_reporting: bool = True,
        logger = None,
        report_cooldown: float = DEFAULT_REPORT_COOLDOWN
    ):

        self.node = node
        self.logger = logger or self.node.get_logger()
        self.publisher = exception_publisher
        self.heartbeat_check_interval = heartbeat_check_interval
        self.heartbeat_timeout_threshold = heartbeat_timeout_threshold
        self.enable_node_exit_reporting = enable_node_exit_reporting
        self.devices: ThreadSafeDict[int, DeviceStatus] = ThreadSafeDict[int, DeviceStatus]()
        self.report_cooldown: float = report_cooldown

        self.node_heartbeat_pub: Optional[Publisher] = None
        self.node_heartbeat_timer = None

        self._exit_reported = False
        self._warned_unregistered_devices: set[int] = set()

        # 定时心跳检测
        self._check_timer = self.node.create_timer(
            timer_period_sec=self.heartbeat_check_interval,
            callback=self._check_heartbeats,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        self.logger.info(
            f"[ExceptionReporter] 初始化完成 | 心跳检测间隔={self.heartbeat_check_interval}s"
        )

    # ========================================================
    # 装饰器接口
    # ========================================================
    def device_heartbeat(self, id_getter: Callable[..., int]):
        """
        装饰设备callback以实现自动心跳与质量检测 + 执行时间记录
        """

        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                device_id = None
                valid = False
                t0 = None
                try:
                    try:
                        device_id = id_getter(*args, **kwargs)
                        frame_data = args[0] if args else None
                        valid = self.update_callback_heartbeat(device_id, frame_data)
                    except Exception as e:
                        self.logger.error(f"[装饰器错误] 心跳更新或执行失败: {e}")
                    # 执行业务逻辑（核心回调）
                    t0 = time.perf_counter()
                    return func(*args, **kwargs)
                finally:
                    if device_id is not None and t0 is not None:
                        dev: DeviceStatus | None = self.devices.get(device_id)
                        if dev and valid:
                            dev.last_callback_end = time.time()

                            duration = time.perf_counter() - t0
                            if duration > dev.exec_timeout:
                                self._maybe_mark_unhealthy(dev, e_state=ExceptionState.EXEC)
                            else:
                                if dev.last_failure_state == ExceptionState.EXEC:
                                    dev.last_failure_state = None
                                    dev.consecutive_timeout_failures = 0

            return wrapper

        return decorator

    # ========================================================
    # 设备注册与更新
    # ========================================================
    def register_device(
        self,
        device_id: int,
        device_name: str,
        device_type: DeviceTypeEnum,
        exception_code: Optional[ExceptionCodeEnum] = None,
        heartbeat_timeout: Optional[float] = None,
        exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
        max_exec_timeout: float = DEFAULT_MAX_EXEC_TIMEOUT,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        consecutive_timeout_threshold: int = DEFAULT_CONSECUTIVE_FAILURE_THRESHOLD,
    ):
        timeout = heartbeat_timeout or self.heartbeat_timeout_threshold
        self.devices.set(
            device_id,
            DeviceStatus(
                id=device_id,
                name=device_name,
                type=device_type,
                exception_code=exception_code,
                heartbeat_timeout=timeout,
                exec_timeout=exec_timeout,
                max_exec_timeout=max_exec_timeout,
                connect_timeout = connect_timeout,
                consecutive_timeout_threshold=consecutive_timeout_threshold,
            ),
        )
        if device_id in self._warned_unregistered_devices:
            self._warned_unregistered_devices.remove(device_id)
        self.logger.info(f"[设备注册] {device_id} hb_timeout={timeout}s exec_timeout={exec_timeout}s max_exec_timeout={max_exec_timeout}s")

    def update_callback_heartbeat(
        self,
        device_id: int,
        data: Any,
    ) -> bool:
        now = time.time()
        dev: DeviceStatus | None = self.devices.get(device_id)

        if not dev:
            # 未注册设备：只警告一次，避免日志泛滥
            if device_id not in self._warned_unregistered_devices:
                self.logger.warning(f"[心跳警告] 未注册设备 {device_id}，忽略心跳更新")
                self._warned_unregistered_devices.add(device_id)
            return True
        valid = self._check_data_quality(dev, data)
        if valid:
            dev.last_heartbeat = now
        #     self.logger.debug(f"[心跳更新] {dev.name} 数据有效 heartbeat={now:.2f}")
        # else:
        #     self.logger.debug(f"[心跳数据无效] {dev.name}")

        return valid

        

    # ========================================================
    # 数据质量检测
    # ========================================================
    def _check_data_quality(self, device: DeviceStatus, data: Any) -> bool:
        """基础质量检查：空帧/None"""
        if data is None:
            return False
        if device.type == DeviceTypeEnum.CAMERA:
            frame = getattr(data, "frame", None)
            if frame is None:
                return False
            if hasattr(frame, "size") and frame.size == 0:
                return False
        return True

    # ========================================================
    # 定时心跳检测
    # ========================================================
    def _check_heartbeats(self):
        now = time.time()

        for dev in self.devices.values():
            hb = dev.last_heartbeat
            end = dev.last_callback_end

            # 情况0: 启动延迟
            if hb == end:
                connect_timeout = now - hb
                if connect_timeout > dev.connect_timeout:
                    self._mark_unhealthy(dev, ExceptionState.CONNECT, connect_timeout)
                continue

            # 情况1: 回调正在执行（last_callback_end < last_heartbeat）
            if hb > end:
                exec_duration = now - hb
                if exec_duration > dev.max_exec_timeout:
                    self._mark_unhealthy(dev, ExceptionState.EXEC, exec_duration)
                continue

            # 情况2: 当前空闲状态（回调已结束）
            cb_gap = now - end

            if cb_gap > dev.heartbeat_timeout:
                # 超时
                self._mark_unhealthy(dev, ExceptionState.EMPTY, cb_gap)
            else:
                # 心跳正常
                self._maybe_mark_healthy(dev)

    # ---------------------------- 辅助函数 ----------------------------
    def _maybe_mark_unhealthy(self, dev: DeviceStatus, e_state: ExceptionState):
        """判断是否应标记为不健康并上报异常"""
        if dev.last_failure_state == e_state:
            dev.consecutive_timeout_failures += 1
        else:
            dev.last_failure_state = e_state
            dev.consecutive_timeout_failures = 1

        if dev.consecutive_timeout_failures >= dev.consecutive_timeout_threshold:
            dev.status = DeviceHealth.UNHEALTHY

            now = time.time()
            reach_threshold = (dev.consecutive_timeout_failures == dev.consecutive_timeout_threshold)

            detail = f"Device {dev.name} received {dev.consecutive_timeout_failures} consecutive {e_state.value}, device may be abnormal"
            if dev.exception_code and (reach_threshold or self._should_report(dev, now)):
                dev.last_report_time = now
                self.report_exception(dev.exception_code, detail)

    def _maybe_mark_healthy(self, dev: DeviceStatus):
        """检测设备是否恢复"""
        dev.last_failure_state = None
        dev.consecutive_timeout_failures = 0

        if dev.status is DeviceHealth.UNHEALTHY or dev.status is DeviceHealth.UNKNOWN:
            dev.status = DeviceHealth.HEALTHY
            current_time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            detail = f"{dev.name} recovered to normal state at {current_time_str}"
            if dev.exception_code:
                self.report_exception_solved(dev.exception_code, detail)
        else:
            # 若设备保持健康，则持续重置计数
            dev.consecutive_timeout_failures = 0

    def _mark_unhealthy(self, dev: DeviceStatus, e_state: ExceptionState, timeout: float):
        """立刻上报异常"""
        is_first = dev.last_failure_state != e_state
        dev.last_failure_state = e_state
        dev.status = DeviceHealth.UNHEALTHY
        dev.consecutive_timeout_failures = 0
        detail = f"Device {dev.name} received {e_state.value}[{timeout:.3f}s], device may be abnormal"
        now = time.time()
        if dev.exception_code and (is_first or self._should_report(dev, now)):
            dev.last_report_time = now
            self.report_exception(dev.exception_code, detail)

    def _should_report(self, dev: DeviceStatus, now: float) -> bool:
        return dev.last_report_time == 0.0 or (now - dev.last_report_time) >= self.report_cooldown
    
    # ========================================================
    # 节点心跳发布
    # ========================================================
    def enable_node_heartbeat_publisher(self, interval: float = 2.0):
        self.node_heartbeat_pub = self.node.create_publisher(
            NodeHeartbeatMsg, DEFAULT_NODE_HEARTBEAT_TOPIC, qos_profile_sensor_data
        )

        def _publish():
            msg = NodeHeartbeatMsg()
            msg.header = Header()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.node_name = self.node.get_name()
            if self.node_heartbeat_pub:
                self.node_heartbeat_pub.publish(msg)

        self.node_heartbeat_timer = self.node.create_timer(interval, _publish)
        self.logger.info(f"[节点心跳] 已启用，间隔 {interval}s")

    # ========================================================
    # 异常上报
    # ========================================================
    def report_exception(self, code: ExceptionCodeEnum, detail: str = "") -> bool:
        if self._publish_exception_msg(code, detail, solved=False):
            self.logger.warning(f"[异常上报] {code.name}: {detail}")
            return True
        return False

    def report_exception_solved(self, code: ExceptionCodeEnum, detail: str = "") -> bool:
        if self._publish_exception_msg(code, detail, solved=True):
            self.logger.info(f"[异常解决] {code.name}: {detail}")
            return True
        return False

    def _publish_exception_msg(
        self,
        code: ExceptionCodeEnum,
        detail: str,
        solved: bool = False,
    ) -> bool:
        """统一构建并发布异常消息"""
        try:
            now_ms = int(time.time() * 1000)

            msg = RtgExceptionMsg()
            msg.exception_code = code.value
            msg.detail = f"({self.node.get_name()}) {detail}"
            msg.happen_time = now_ms
            msg.solve_time = now_ms if solved else 0
            msg.has_solved = solved

            msg.header = Header()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.header.frame_id = self.node.get_name()

            self.publisher.publish(msg)
            return True
        except Exception as e:
            self.logger.error(f"[消息发送失败] {e}")
            return False

    # ========================================================
    # 清理与销毁
    # ========================================================
    def destroy(self):
        """执行清理并上报节点退出"""
        try:
            if not self._exit_reported:
                self._exit_reported = True
                
                for timer in [self._check_timer, self.node_heartbeat_timer]:
                    if timer:
                        timer.cancel()

                if self.enable_node_exit_reporting:
                    current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                    node_name = self.node.get_name()
                    detail = f"节点已销毁退出: {current_time}|节点名称: {node_name}"

                    self.report_exception(ExceptionCodeEnum.E207, detail)

                    # 确保消息发送
                    time.sleep(0.1)

                self.devices.clear()
                self.logger.info("[ExceptionReporter] 已执行退出清理")
        except Exception as e:
            self.logger.exception(f"[ExceptionReporter.destroy] 异常: {e}")


# ===========================================================
# 工厂函数
# ===========================================================
def create_exception_reporter(
    node: Node,
    topic: str = DEFAULT_EXCEPTION_TOPIC,
    qos_profile=None,
    heartbeat_check_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
    heartbeat_timeout_threshold: float = DEFAULT_HEARTBEAT_TIMEOUT,
    enable_node_exit_reporting: bool = True,
    logger=None,
    report_cooldown: float = DEFAULT_REPORT_COOLDOWN,
) -> ExceptionReporter:
    pub = node.create_publisher(RtgExceptionMsg, topic, qos_profile or 10)
    return ExceptionReporter(
        node=node,
        exception_publisher=pub,
        heartbeat_check_interval=heartbeat_check_interval,
        heartbeat_timeout_threshold=heartbeat_timeout_threshold,
        enable_node_exit_reporting=enable_node_exit_reporting,
        report_cooldown=report_cooldown,
        logger=logger,
    )
