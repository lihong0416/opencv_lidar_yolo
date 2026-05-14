from abc import ABC, abstractmethod
import time

from dataclasses import dataclass, field


from rtg_dao_package.entity import ImuConfig

@dataclass
class ImuData:
    _roll_deg: float = 0.0
    _pitch_deg: float = 0.0
    _yaw_deg: float = 0.0
    _xrate_deg_s: float = 0.0
    _yrate_deg_s: float = 0.0
    _zrate_deg_s: float = 0.0
    _xacc_g: float = 0.0
    _yacc_g: float = 0.0
    _zacc_g: float = 0.0
    _xgyro_temp_c: float = 0.0
    _ygyro_temp_c: float = 0.0
    _zgyro_temp_c: float = 0.0
    timestamp: float = field(default_factory=time.time)


class ImuBase(ABC):
    def __init__(self, config: ImuConfig) -> None:
        self.config = config
        self.id: int = config.id
        self.name: str = config.name
        self.ip: str = config.ip
        self.port: int = config.port
        self.baudrate: int = config.baudrate
        self.bytesize: int = config.bytesize
        self.parity: str = config.parity
        self.stopbits: int = config.stopbits
        self.topic: str = config.get_topic_str()
        self.retry_timeout: float = 3.0

    @abstractmethod
    def connect(self):
        """
        Connect to the IMU device.
        """
        pass

    @abstractmethod
    def close(self):
        """
        Disconnect from the IMU device.
        """
        pass

    @abstractmethod
    def read_data(self) -> ImuData | None:
        """
        Read data from the IMU device.
        """
        pass

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        pass
