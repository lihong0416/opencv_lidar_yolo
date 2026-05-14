from abc import ABC, abstractmethod
from collections import deque
from datetime import datetime
import time
from typing import Any, NamedTuple

from cv2 import Mat
import numpy as np

from rtg_dao_package.entity import CameraConfig


class FrameStruct(NamedTuple):
    frame: Mat | np.ndarray[Any, np.dtype[np.integer[Any] | np.floating[Any]]]
    timestamp: datetime


class CameraBase(ABC):
    @abstractmethod
    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self.id: int = config.id
        self.name: str = config.name
        self.ip: str = config.ip
        self.username: str = config.username
        self.password: str = config.password
        self.port: int = config.port
        self.skip_interval: int = config.skip_interval  # 跳帧间隔
        self.skip_frame_count: int = 0  # 记录已跳过的帧数
        self.cache: deque[FrameStruct] = deque(maxlen=config.cache_maxlen)  # 缓存队列
        self.topic = config.get_topic_str()
        self.retry_timeout = 5
        self.retry_count = 0
        self.is_retrying = False

    @abstractmethod
    def init_unitl_success(self) -> None:
        pass

    @abstractmethod
    def open(self) -> None:
        pass

    @abstractmethod
    def close(self) -> None:
        pass

    @abstractmethod
    def get_parameter(self, param_name: str) -> str:
        pass

    @abstractmethod
    def set_parameter(self, param_name: str, param_value: str) -> None:
        pass

    @abstractmethod
    def start_grab(self) -> None:
        pass

    @abstractmethod
    def stop_grab(self) -> None:
        pass

    @abstractmethod
    def get_frame(self) -> FrameStruct | None:
        pass

    @property
    @abstractmethod
    def is_grabbing(self) -> bool:
        pass

    @property
    @abstractmethod
    def is_opened(self) -> bool:
        pass

    @abstractmethod
    def retry(self):
        pass

    @abstractmethod
    def quit(self):
        pass