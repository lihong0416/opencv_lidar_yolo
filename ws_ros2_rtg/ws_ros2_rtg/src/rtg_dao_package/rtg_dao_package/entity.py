from datetime import datetime
import time
from typing import List
from sqlalchemy import (
    Boolean,
    Column,
    ForeignKey,
    Integer,
    String,
    JSON,
    Enum,
    BigInteger,
    DateTime,
    Table,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, declarative_base, relationship, backref

from py_common_package.mixin import ReprMixin

from .enums import (
    CameraDeviceMakerEnum,
    CameraParameterEnum,
    DeviceTypeEnum,
    ImuMakerEnum,
    LaserSensorMakerEnum,
    LidarDeviceMakerEnum,
    LivoxRosDriverEnum,
    RtkMakerEnum,
    ActionTypeEnum,
    CameraResolutionEnum,
)


Base = declarative_base()

# region Base


class IntIdBase(ReprMixin, Base):
    __abstract__ = True
    id: Mapped[int] = Column(Integer, primary_key=True, autoincrement=True)


# endregion

# region Middle Table

algorithm_service_config_device_config = Table(
    "algorithm_service_config_device_config",
    Base.metadata,
    Column(
        "algorithm_service_config_id",
        ForeignKey("algorithm_service_config.id"),
        primary_key=True,
    ),
    Column("device_config_id", ForeignKey("device_config.id"), primary_key=True),
)

api_config_algorithm_service_config = Table(
    "api_config_algorithm_service_config",
    Base.metadata,
    Column("api_config_id", ForeignKey("api_config.id"), primary_key=True),
    Column(
        "algorithm_service_config_id",
        ForeignKey("algorithm_service_config.id"),
        primary_key=True,
    ),
)

model_config_device_config = Table(
    "model_config_device_config",
    Base.metadata,
    Column(
        "model_config_id",
        ForeignKey("model_config.id"),
        primary_key=True,
    ),
    Column("device_config_id", ForeignKey("device_config.id"), primary_key=True),
)

# endregion


# region Device


class DeviceConfig(IntIdBase):
    __tablename__ = "device_config"

    name: Mapped[str] = Column(String)
    ip: Mapped[str] = Column(String)
    model: Mapped[str] = Column(String)
    enabled: Mapped[bool] = Column(Boolean, default=True)
    type: Mapped[DeviceTypeEnum] = Column(Enum(DeviceTypeEnum))

    __mapper_args__ = {
        "polymorphic_identity": "device_config",
        "polymorphic_on": type,
    }

    algorithm_service_model_config_list: Mapped[List["AlgorithmServiceModelConfig"]] = relationship(
        back_populates="device_config",
        lazy="joined",
        cascade="all",
    )

    def get_topic_str(self) -> str:
        pass


class CameraConfig(DeviceConfig):
    __tablename__ = "camera_config"

    topic_template: str = "/rtg/camera_topic_{0}"

    id: Mapped[int] = Column(Integer, ForeignKey("device_config.id"), primary_key=True)
    username: Mapped[str] = Column(String)
    password: Mapped[str] = Column(String)
    port: Mapped[int] = Column(Integer)
    cache_maxlen: Mapped[int] = Column(Integer, default=2)
    skip_interval: Mapped[int] = Column(Integer, default=1)
    maker: Mapped[CameraDeviceMakerEnum] = Column(Enum(CameraDeviceMakerEnum))
    resolution: Mapped[CameraResolutionEnum] = Column(Enum(CameraResolutionEnum), default=CameraResolutionEnum.HD_720P)

    parameter_list: Mapped[List["CameraParameter"]] = relationship(
        "CameraParameter",
        backref=backref("camera", lazy="joined"),
        lazy="joined",
        cascade="all",
    )

    __mapper_args__ = {
        "polymorphic_identity": DeviceTypeEnum.CAMERA,
    }

    def __init__(self):
        super().__init__()
        self.parameter_list = []

    def get_topic_str(self) -> str:
        return self.topic_template.format(self.id)


class LidarConfig(DeviceConfig):
    __tablename__ = "lidar_config"

    topic_template: str = "/livox/lidar_{0}"
    imu_topic_template: str = "/livox/imu_{0}"
    laser_topic_template: str = "/rtg/lidar_topic_{0}"

    id: Mapped[int] = Column(Integer, ForeignKey("device_config.id"), primary_key=True)
    maker: Mapped[LidarDeviceMakerEnum] = Column(Enum(LidarDeviceMakerEnum))
    driver: Mapped[LivoxRosDriverEnum] = Column(Enum(LivoxRosDriverEnum))
    broadcast_code: Mapped[str] = Column(String)

    __mapper_args__ = {
        "polymorphic_identity": DeviceTypeEnum.LIDAR,
    }

    def get_topic_str(self) -> str | None:
        lidar_topic = None
        if self.maker == LidarDeviceMakerEnum.LIVOX:
            if self.driver == LivoxRosDriverEnum.LIVOX_ROS_DRIVER2:
                if self.ip:
                    lidar_topic_id = self.ip.replace(".", "_")
                    lidar_topic = self.topic_template.format(lidar_topic_id)
            elif self.driver == LivoxRosDriverEnum.LIVOX_ROS2_DRIVER:
                if self.broadcast_code:
                    lidar_topic = self.topic_template.format(self.broadcast_code)
        elif self.maker == LidarDeviceMakerEnum.PAVO2:
            lidar_topic = self.laser_topic_template.format(self.id)
        return lidar_topic

    def get_imu_topic_str(self) -> str | None:
        imu_topic = None
        if self.maker == LidarDeviceMakerEnum.LIVOX:
            if self.driver == LivoxRosDriverEnum.LIVOX_ROS_DRIVER2:
                if self.ip:
                    imu_topic_id = self.ip.replace(".", "_")
                    imu_topic = self.imu_topic_template.format(imu_topic_id)
            elif self.driver == LivoxRosDriverEnum.LIVOX_ROS2_DRIVER:
                if self.broadcast_code:
                    imu_topic = self.imu_topic_template.format(self.broadcast_code)

        return imu_topic


class LaserSensorConfig(DeviceConfig):
    __tablename__ = "laser_sensor_config"

    topic_template: str = "/rtg/laser_topic_{0}"
    id: Mapped[int] = Column(Integer, ForeignKey("device_config.id"), primary_key=True)
    maker: Mapped[LaserSensorMakerEnum] = Column(Enum(LaserSensorMakerEnum))

    __mapper_args__ = {
        "polymorphic_identity": DeviceTypeEnum.LASER,
    }

    def get_topic_str(self) -> str:
        return self.topic_template.format(self.id)


class ImuConfig(DeviceConfig):
    __tablename__ = "imu_config"

    topic_template: str = "/rtg/imu_topic_{0}"
    id: Mapped[int] = Column(Integer, ForeignKey("device_config.id"), primary_key=True)
    maker: Mapped[ImuMakerEnum] = Column(Enum(ImuMakerEnum))
    port: Mapped[int] = Column(Integer)
    baudrate: Mapped[int] = Column(Integer)
    bytesize: Mapped[int] = Column(Integer)
    parity: Mapped[str] = Column(String)
    stopbits: Mapped[int] = Column(Integer)
    frequency: Mapped[int] = Column(Integer)

    __mapper_args__ = {
        "polymorphic_identity": DeviceTypeEnum.IMU,
    }

    def get_topic_str(self) -> str:
        return self.topic_template.format(self.id)


class RtkConfig(DeviceConfig):
    __tablename__ = "rtk_config"

    topic_template: str = "/rtg/rtk_topic_{0}"
    id: Mapped[int] = Column(Integer, ForeignKey("device_config.id"), primary_key=True)
    port: Mapped[int] = Column(Integer)
    nmea_type: Mapped[str] = Column(String)
    frequency: Mapped[int] = Column(Integer)
    maker: Mapped[RtkMakerEnum] = Column(Enum(RtkMakerEnum))

    __mapper_args__ = {
        "polymorphic_identity": DeviceTypeEnum.RTK,
    }

    def get_topic_str(self) -> str:
        return self.topic_template.format(self.id)


class PlcConfig(DeviceConfig):
    __tablename__ = "plc_config"

    topic_template: str = "/rtg/plc_topic_{0}"
    id: Mapped[int] = Column(Integer, ForeignKey("device_config.id"), primary_key=True)
    url: Mapped[str] = Column(String)
    frequency: Mapped[int] = Column(Integer)

    __mapper_args__ = {
        "polymorphic_identity": DeviceTypeEnum.PLC,
    }

    def get_topic_str(self) -> str:
        return self.topic_template.format(self.id)


# endregion


# region Device Parameter


class CameraParameter(IntIdBase):
    __tablename__ = "camera_parameter"

    camera_id: Mapped[int] = Column(Integer, ForeignKey("camera_config.id"))
    param: Mapped[CameraParameterEnum] = Column(Enum(CameraParameterEnum))
    value: Mapped[str] = Column(String)


# endregion


# region Sys Msg/Log


class ZmqMsg(IntIdBase):
    __tablename__ = "zmq_msg"

    msg_uid: Mapped[str] = Column(String)
    msg_name: Mapped[str] = Column(String)
    sender: Mapped[str] = Column(String)
    receiver: Mapped[str] = Column(String)
    timestamp: Mapped[int] = Column(BigInteger, default=int(time.time() * 1000))
    crane_id: Mapped[str] = Column(String)
    data: Mapped[JSON] = Column(JSON)


class SysLog(IntIdBase):
    __tablename__ = "sys_log"

    timestamp: Mapped[datetime] = Column(DateTime)
    log_level: Mapped[str] = Column(String)
    message: Mapped[str] = Column(String)
    exception: Mapped[str] = Column(String)
    category: Mapped[str] = Column(String)


# endregion

# region  model config


class ModelConfig(IntIdBase):
    __tablename__ = "model_config"

    name: Mapped[str] = Column(String, unique=True)
    topic: Mapped[str] = Column(String, unique=True)
    action_type: Mapped[ActionTypeEnum] = Column(Enum(ActionTypeEnum))
    model_path: Mapped[str] = Column(String)
    config_path: Mapped[str] = Column(String)
    enabled: Mapped[bool] = Column(Boolean, default=True)

    device_list: Mapped[List[DeviceConfig]] = relationship(
        "DeviceConfig", secondary=model_config_device_config, lazy="joined"
    )

    algorithm_service_model_config_list: Mapped[List["AlgorithmServiceModelConfig"]] = relationship(
        back_populates="model_config", cascade="all", lazy="joined"
    )

    def __init__(self):
        super().__init__()
        self.device_list = []
        self.algorithm_service_model_config_list = []

    def get_enabled_camera_configs(self, service_config_id: int | None = None) -> list[CameraConfig]:
        if service_config_id is None:
            return list(set([
                algl_model.device_config
                for algl_model in self.algorithm_service_model_config_list
                if algl_model.device_config.enabled and algl_model.device_config.type is DeviceTypeEnum.CAMERA
            ]))
        else:
            return [
                algl_model.device_config
                for algl_model in self.algorithm_service_model_config_list
                if algl_model.device_config.enabled and algl_model.device_config.type is DeviceTypeEnum.CAMERA
                and algl_model.algorithm_service_config_id == service_config_id
            ]


# endregion

# region Api/AlgorithmService


class ApiConfig(IntIdBase):
    __tablename__ = "api_config"

    name: Mapped[str] = Column(String, unique=True)
    sender_name: Mapped[str] = Column(String, unique=True)
    crane_id: Mapped[str] = Column(String)
    description: Mapped[str] = Column(String)
    zmq_boardcast_pub_url: Mapped[str] = Column(String)
    zmq_bind_url: Mapped[str] = Column(String)
    zmq_connect_url: Mapped[str] = Column(String)
    default_receiver: Mapped[str] = Column(String, default="MC")
    recv_interval: Mapped[int] = Column(Integer, default=10)
    debug: Mapped[bool] = Column(Boolean, default=False)

    algorithm_service_config_list: Mapped[List["AlgorithmServiceConfig"]] = relationship(
        secondary=api_config_algorithm_service_config,
        lazy="joined",
    )

    def __init__(self):
        super().__init__()
        self.rtg_component_list = []


class AlgorithmServiceConfig(IntIdBase):
    __tablename__ = "algorithm_service_config"

    name: Mapped[str] = Column(String, unique=True)
    is_publisher: Mapped[bool] = Column(Boolean)
    is_service: Mapped[bool] = Column(Boolean)
    is_action: Mapped[bool] = Column(Boolean)

    device_list: Mapped[List[DeviceConfig]] = relationship(
        "DeviceConfig", secondary=algorithm_service_config_device_config, lazy="joined"
    )

    algorithm_service_model_config_list: Mapped[List["AlgorithmServiceModelConfig"]] = relationship(
        back_populates="algorithm_service_config", cascade="all", lazy="joined"
    )

    def __init__(self):
        super().__init__()
        self.device_list = []
        self.algorithm_service_model_config_list = []

    def get_enabled_camera_configs(self) -> list[CameraConfig]:
        return list(set(
            [
                algl_model.device_config
                for algl_model in self.algorithm_service_model_config_list
                if algl_model.device_config.enabled
                and algl_model.model_config.enabled
                and algl_model.device_config.type is DeviceTypeEnum.CAMERA
            ]
        ))

    def get_enabled_model_configs(self) -> list[ModelConfig]:
        return list(set([
            algl_model.model_config
            for algl_model in self.algorithm_service_model_config_list
            if algl_model.model_config.enabled
        ]))


# endregion


class AlgorithmServiceModelConfig(IntIdBase):
    __tablename__ = "algorithm_service_config_model_config"

    algorithm_service_config_id: Mapped[int] = Column(
        Integer, ForeignKey("algorithm_service_config.id"), nullable=False
    )
    model_config_id: Mapped[int] = Column(Integer, ForeignKey("model_config.id"), nullable=False)
    device_config_id: Mapped[int] = Column(Integer, ForeignKey("device_config.id"), nullable=False)

    algorithm_service_config: Mapped[AlgorithmServiceConfig] = relationship(
        back_populates="algorithm_service_model_config_list", lazy="joined"
    )
    model_config: Mapped[ModelConfig] = relationship(
        back_populates="algorithm_service_model_config_list", lazy="joined"
    )
    device_config: Mapped[DeviceConfig] = relationship(
        back_populates="algorithm_service_model_config_list", lazy="joined"
    )

    __table_args__ = (
        UniqueConstraint(
            "algorithm_service_config_id",
            "model_config_id",
            "device_config_id",
            name="uq_algsvc_model_device",
        ),
    )
