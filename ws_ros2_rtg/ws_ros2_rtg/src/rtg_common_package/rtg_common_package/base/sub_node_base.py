from datetime import datetime
import time

from loguru._logger import Logger as _Logger

from algorithms_package.configs.algl_config_base import (
    AlglConfigBase,
)
from rclpy.subscription import Subscription
from rtg_common_package.base.camera_base import CameraBase, FrameStruct
from rtg_common_package.exception_monitor import ExceptionReporter, create_exception_reporter
from rtg_common_package.exception_monitor import DEFAULT_EXCEPTION_TOPIC
from rtg_common_package.loggers.logger_utils import create_global_logger
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from builtin_interfaces.msg import Time
from typing import Generic, List, TypeVar
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_dao_package.entity import (
    AlgorithmServiceConfig,
    CameraConfig,
    DeviceConfig,
    ImuConfig,
    LaserSensorConfig,
    LidarConfig,
    PlcConfig,
    RtkConfig,
)
from rtg_dao_package.enums import (
    CameraParameterEnum,
    DeviceTypeEnum,
)
from sensor_device_interfaces.msg._camera_msg import CameraMsg
from abc import ABCMeta, abstractmethod
from sensor_msgs.msg import PointCloud2, LaserScan, Imu, PointCloud
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from rclpy.qos import qos_profile_sensor_data
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
import time
from algorithms_package.algl_utils.config_util import get_algl_config
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
import threading

class DeviceSubNodeBase(Node, metaclass=ABCMeta):
    def __init__(self, name: str, device_list: list[DeviceConfig]):
        super().__init__(name)
        self.logger = self.get_logger()

        self.camera_subscriber_dict: dict[int, Subscription] = {}
        self.lidar_subscriber_dict: dict[int, Subscription] = {}
        self.laser_subscriber_dict: dict[int, Subscription] = {}
        self.imu_subscriber_dict: dict[int, Subscription] = {}
        self.rtk_subscriber_dict: dict[int, Subscription] = {}
        self.plc_subscriber_dict: dict[int, Subscription] = {}
        self.camera_device_dict: dict[int, CameraBase] = {}

        self.init_devices(device_list)
        self.init_device_subscribers(device_list)

    def init_devices(self, device_list: list[DeviceConfig]) -> None:
        init_camera_devices(self, [device for device in device_list if device.type is DeviceTypeEnum.CAMERA])

    def init_device_subscribers(self, device_list: list[DeviceConfig]) -> None:
        # init_camera_subscribers(self, [device for device in device_list if device.type is DeviceTypeEnum.CAMERA])
        init_lidar_subscribers(self, [device for device in device_list if device.type is DeviceTypeEnum.LIDAR])
        init_laser_subscribers(self, [device for device in device_list if device.type is DeviceTypeEnum.LASER])
        init_imu_subscribers(self, [device for device in device_list if device.type is DeviceTypeEnum.IMU])
        init_rtk_subscribers(self, [device for device in device_list if device.type is DeviceTypeEnum.RTK])
        init_plc_subscribers(self, [device for device in device_list if device.type is DeviceTypeEnum.PLC])

    def destroy_node(self) -> None:
        for cam in self.camera_device_dict.values():
            cam.quit()
        super().destroy_node()

    def _camera_callback(self, msg: CameraMsg) -> None:
        pass

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int) -> None:
        pass

    def _lidar_callback(self, msg: PointCloud2, lidar_id: int) -> None:
        pass

    def _laser_callback(self, msg: PointCloud | LaserScan, id: int) -> None:
        pass

    def _imu_callback(self, msg: ImuMsg | Imu, id: int) -> None:
        pass

    def _rtk_callback(self, msg: RtkMsg) -> None:
        pass

    def _plc_callback(self, msg: PlcMsg) -> None:
        pass

    def _formatStamp(self, stamp: Time) -> str:
        total_seconds = stamp.sec + stamp.nanosec / 1e9
        dt = datetime.fromtimestamp(total_seconds)
        return dt.strftime("%Y-%m-%d %H:%M:%S.%f")


TConfig = TypeVar("TConfig", bound=AlglConfigBase)


class AlgorithmServiceNodeBase(DeviceSubNodeBase, Generic[TConfig]):
    def __init__(self, algorithm_service_config: AlgorithmServiceConfig):
        self.config: AlgorithmServiceConfig = algorithm_service_config
        self.enabled_device_list: List[DeviceConfig] = [
            device for device in algorithm_service_config.device_list if device.enabled
        ]
        super().__init__(algorithm_service_config.name, self.enabled_device_list)
        self.ALGL_CONFIG: TConfig = get_algl_config()
        self.logger: _Logger = create_global_logger(
            log_format=self.ALGL_CONFIG.LOG_FORMAT,
            log_level=self.ALGL_CONFIG.LOG_LEVEL,
            log_sink=self.ALGL_CONFIG.LOG_SINK,
            log_rotation=self.ALGL_CONFIG.LOG_ROTATION,
            log_retention=self.ALGL_CONFIG.LOG_RETENTION,
        )
        self.logger.info(
            f"{self.get_name()} device (name, id, ip, enabled) list: "
            f"{[(d.name, d.id, d.ip, d.enabled) for d in self.config.device_list]}"
        )


class AlgorithmServiceNodeWithExceptionReporter(AlgorithmServiceNodeBase[TConfig]):
    """
    算法服务节点基类，集成异常上报功能

    功能特性：
    1. 继承AlgorithmServiceNodeBase的所有功能
    2. 自动集成异常上报、心跳检测、设备注册等功能
    3. 自动从config.device_list注册设备
    4. 提供便捷的异常上报方法
    """

    def __init__(
        self,
        algorithm_service_config: AlgorithmServiceConfig,
        exception_topic: str = DEFAULT_EXCEPTION_TOPIC,
        heartbeat_check_interval: float = 0.5,
        heartbeat_timeout_threshold: float = 0.24,
        enable_node_exit_reporting: bool = True,
        auto_register_devices: bool = True,
        register_black_set: set[str] | None = None,
    ):
        """
        初始化算法服务节点，集成异常上报功能

        Args:
            algorithm_service_config: 算法服务配置
            exception_topic: 异常上报话题
            heartbeat_check_interval: 心跳检测间隔（秒）
            heartbeat_timeout_threshold: 心跳超时阈值（秒）
            enable_node_exit_reporting: 是否启用节点退出自动上报
            auto_register_devices: 是否自动注册设备
            register_black_set: 设备注册黑名单（只在启用自动注册设备时生效）
        """
        self._register_exit_callback()

        # 先初始化AlgorithmServiceNodeBase
        super().__init__(algorithm_service_config)

        self.exception_reporter: ExceptionReporter = create_exception_reporter(
            node=self,
            topic=exception_topic,
            heartbeat_check_interval=heartbeat_check_interval,
            heartbeat_timeout_threshold=heartbeat_timeout_threshold,
            enable_node_exit_reporting=enable_node_exit_reporting,
            logger=self.logger,
        )

        self.exception_reporter.enable_node_heartbeat_publisher()

        if auto_register_devices:
            self._auto_register_devices(register_black_set)

        self._init_heartbeat_decorator()

    def _register_exit_callback(self):
        import signal
        old_handlers = {  
            sig: signal.getsignal(sig)  
            for sig in [signal.SIGINT, signal.SIGTERM, signal.SIGQUIT]  
        }  

        def custom_signal_handler(sig, frame):
            self.logger.info(f"Signal {sig} received. Sending shutdown message...")
            try:
                self.destroy_node()
            except Exception as e:
                self.logger.error(f"销毁节点时发生异常: {e}")
            # 调用旧的信号处理器
            old_handler = old_handlers.get(sig)
            if callable(old_handler):
                old_handler(sig, frame)

        # 注册自定义信号处理器
        for sig in old_handlers:
            signal.signal(sig, custom_signal_handler)

    def _auto_register_devices(self, register_black_set: set[str] | None = None):
        if not register_black_set:
            register_black_set = set()

        for device in self.config.device_list:
            if device.name in register_black_set:
                continue

            if device.type == DeviceTypeEnum.CAMERA:
                self.exception_reporter.register_device(
                    device_id=device.id,
                    device_name=device.name,
                    device_type=DeviceTypeEnum.CAMERA,
                    exception_code=ExceptionCodeEnum.E201,
                    heartbeat_timeout=5.0,
                )
            elif device.type == DeviceTypeEnum.LIDAR:
                self.exception_reporter.register_device(
                    device_id=device.id,
                    device_name=device.name,
                    device_type=DeviceTypeEnum.LIDAR,
                    exception_code=ExceptionCodeEnum.E202,
                    heartbeat_timeout=5.0,
                )
            elif device.type == DeviceTypeEnum.LASER:
                self.exception_reporter.register_device(
                    device_id=device.id,
                    device_name=device.name,
                    device_type=DeviceTypeEnum.LASER,
                    exception_code=ExceptionCodeEnum.E202,
                    heartbeat_timeout=5.0,
                )
            elif device.type == DeviceTypeEnum.PLC:
                self.exception_reporter.register_device(
                    device_id=device.id,
                    device_name=device.name,
                    device_type=DeviceTypeEnum.PLC,
                    exception_code=ExceptionCodeEnum.E203,
                    heartbeat_timeout=5.0,
                )
            elif device.type == DeviceTypeEnum.RTK:
                self.exception_reporter.register_device(
                    device_id=device.id,
                    device_name=device.name,
                    device_type=DeviceTypeEnum.RTK,
                    exception_code=ExceptionCodeEnum.E204,
                    heartbeat_timeout=5.0,
                )
            elif device.type == DeviceTypeEnum.IMU:
                self.exception_reporter.register_device(
                    device_id=device.id,
                    device_name=device.name,
                    device_type=DeviceTypeEnum.IMU,
                    exception_code=ExceptionCodeEnum.E205,
                    heartbeat_timeout=5.0,
                )

    def _init_heartbeat_decorator(self):
        self._camera_device_callback = self.exception_reporter.device_heartbeat(lambda frame, camera_id: camera_id)(self._camera_device_callback)
        self._lidar_callback = self.exception_reporter.device_heartbeat(lambda msg, lidar_id: lidar_id)(self._lidar_callback)
        self._imu_callback = self.exception_reporter.device_heartbeat(lambda msg, id: id)(self._imu_callback)
        self._laser_callback = self.exception_reporter.device_heartbeat(lambda msg, id: id)(self._laser_callback)
        self._rtk_callback = self.exception_reporter.device_heartbeat(lambda msg: msg.rtk_id)(self._rtk_callback)
        self._plc_callback = self.exception_reporter.device_heartbeat(lambda msg: msg.plc_id)(self._plc_callback)

    def destroy_node(self):
        self.exception_reporter.destroy()
        super().destroy_node()


def init_camera_subscribers(node: DeviceSubNodeBase, camera_list: List[CameraConfig]):
    for camera in [o for o in camera_list if o.enabled]:
        camera_id = camera.id
        camera_topic = camera.get_topic_str()
        cb_group = MutuallyExclusiveCallbackGroup()
        subscriber: Subscription = node.create_subscription(
            msg_type=CameraMsg,
            topic=camera_topic,
            qos_profile=qos_profile_sensor_data,
            callback_group=cb_group,
            callback=node._camera_callback,
        )
        node.camera_subscriber_dict[camera_id] = subscriber


def init_camera_devices(node: DeviceSubNodeBase, camera_list: List[CameraConfig]):
    from rtg_camera_package.devices.camera_factory import CameraFactory

    def _init_one_camera(config: CameraConfig) -> None:
        while (cam := CameraFactory.Create(config)) is None:
            time.sleep(2)
        cam.init_unitl_success()
        fps_param = next(
            filter(lambda o: o.param == CameraParameterEnum.FPS, config.parameter_list),
            None,
        )
        node.camera_device_dict[config.id] = cam
        fps: int = int(fps_param.value) if fps_param else 25
        cb_group = MutuallyExclusiveCallbackGroup()

        node.create_timer(
            timer_period_sec=1 / fps,
            callback=lambda cam=cam: node._camera_device_callback(cam.get_frame(), cam.id),
            callback_group=cb_group,
        )

    for config in [o for o in camera_list if o.enabled]:
        t = threading.Thread(
            target=_init_one_camera,
            args=(config,),
            name=f"init_cam_{config.id}",
            daemon=True,
        )
        t.start()


def init_lidar_subscribers(node: DeviceSubNodeBase, lidar_list: List[LidarConfig]):
    for lidar in [o for o in lidar_list if o.enabled]:
        lidar_id: int = lidar.id
        lidar_topic: str | None = lidar.get_topic_str()
        if lidar_topic:
            print(lidar_id, lidar_topic)
            cb_group = MutuallyExclusiveCallbackGroup()
            subscriber = node.create_subscription(
                PointCloud2,
                lidar_topic,
                qos_profile=qos_profile_sensor_data,
                callback_group=cb_group,
                callback=(lambda msg, id=lidar_id: node._lidar_callback(msg, id)),
            )
            node.lidar_subscriber_dict[lidar_id] = subscriber


def init_laser_subscribers(node: DeviceSubNodeBase, laser_list: List[LaserSensorConfig]):
    for laser in [o for o in laser_list if o.enabled]:
        laser_id = laser.id
        laser_topic = laser.get_topic_str()
        cb_group = MutuallyExclusiveCallbackGroup()
        subscriber = node.create_subscription(
            msg_type=PointCloud,
            topic=laser_topic,
            qos_profile=10,
            callback_group=cb_group,
            callback=(lambda msg, id=laser_id: node._laser_callback(msg, id)),
        )
        node.laser_subscriber_dict[laser_id] = subscriber


def init_imu_subscribers(
    node: DeviceSubNodeBase,
    imu_list: List[ImuConfig],
    lidar_list: list[LidarConfig] = [],
):
    for imu in [o for o in imu_list if o.enabled]:
        imu_id = imu.id
        imu_topic = imu.get_topic_str()
        cb_group = MutuallyExclusiveCallbackGroup()
        subscriber = node.create_subscription(
            msg_type=ImuMsg,
            topic=imu_topic,
            qos_profile=10,
            callback_group=cb_group,
            callback=(lambda msg, id=imu_id: node._imu_callback(msg, id)),
        )
        node.imu_subscriber_dict[imu_id] = subscriber

    for lidar in [o for o in lidar_list if o.enabled]:
        imu_id = lidar.id
        imu_topic = lidar.get_imu_topic_str()

        if imu_topic is None:
            continue

        cb_group = MutuallyExclusiveCallbackGroup()
        subscriber = node.create_subscription(
            msg_type=Imu,
            topic=imu_topic,
            qos_profile=10,
            callback_group=cb_group,
            callback=(lambda msg, id=imu_id: node._imu_callback(msg, id)),
        )
        node.imu_subscriber_dict[imu_id] = subscriber


def init_rtk_subscribers(node: DeviceSubNodeBase, rtk_list: List[RtkConfig]):
    for rtk in [o for o in rtk_list if o.enabled]:
        rtk_id = rtk.id
        rtk_topic = rtk.get_topic_str()
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth = 1
        subscriber = node.create_subscription(
            msg_type=RtkMsg,
            topic=rtk_topic,
            qos_profile=qos_profile_sensor_data,
            callback_group=cb_group,
            callback=(lambda msg: node._rtk_callback(msg)),
        )
        node.rtk_subscriber_dict[rtk_id] = subscriber


def init_plc_subscribers(node: DeviceSubNodeBase, plc_list: list[PlcConfig]):
    for plc in [o for o in plc_list if o.enabled]:
        plc_id = plc.id
        plc_topic = plc.get_topic_str()
        cb_group = MutuallyExclusiveCallbackGroup()
        subscriber = node.create_subscription(
            PlcMsg,
            plc_topic,
            qos_profile=qos_profile_sensor_data,
            callback_group=cb_group,
            callback=(lambda msg: node._plc_callback(msg)),
        )
        node.plc_subscriber_dict[plc_id] = subscriber
