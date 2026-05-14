from abc import ABC, abstractmethod
import time

from dataclasses import dataclass, field
from typing import Optional, TypeVar, Union, Generic

import pynmea2

from rtg_dao_package.entity import RtkConfig

T = TypeVar('T', bound=Union['GGA', 'RMC', 'VTG'])

@dataclass
class RtkData(Generic[T]):
    timestamp: float = field(default_factory=time.time)  # 接收时间戳
    data: Optional[T] = None


@dataclass
class GGA:
    utc_time: str  # UTC时间(HHMMSS)
    latitude: float  # 纬度（十进制度）
    ns_indicator: str  # N: 北纬 S: 南纬
    longitude: float  # 经度（十进制度）
    ew_indicator: str  # E: 东经 W: 西经
    position_fix_indicator: int  # 定位状态 0=未定位；1=GPS定位；2=差分
    satellites_used: int  # 使用定位的卫星数量
    hdop: float  # 水平精确度因子
    msl_altitude: float  # 海拔高度
    msl_units: str  # 海拔单位（M/米）
    geoid_separation: Optional[float]  # 大地水准面分离高度
    geoid_units: Optional[str]  # 单位
    age_of_diff_corr: Optional[float]  # 差分校正年龄
    diff_ref_station_id: Optional[str]  # 差分参考站ID


@dataclass
class RMC:
    utc_time: str  # UTC时间（hhmmss.sss）
    status: str  # 状态，A=有效，V=无效
    latitude: float  # 纬度
    ns_indicator: str  # N/S
    longitude: float  # 经度
    ew_indicator: str  # E/W
    speed_over_ground: float  # 地面速率（节）
    course_over_ground: float  # 地面航向（度）
    date: str  # 日期（ddmmyy）
    magnetic_variation: Optional[float]  # 磁偏角
    magnetic_var_direction: Optional[str]  # 磁偏角方向（E/W）
    mode: Optional[str]  # 模式指示


@dataclass
class VTG:
    true_track_deg: Optional[float]  # 对地真航向（度）
    true_track_indicator: Optional[str]  # T，表示前一数值为真航向
    mag_track_deg: Optional[float]  # 对地磁航向（度）
    mag_track_indicator: Optional[str]  # M，表示前一数值为磁航向
    speed_knots: Optional[float]  # 地面速率（节）
    speed_knots_unit: Optional[str]  # N，节
    speed_kmh: Optional[float]  # 地面速率（km/h）
    speed_kmh_unit: Optional[str]  # K，km/h
    mode: Optional[str]  # 模式指示


@dataclass
class ZDA:
    utc_time: str  # UTC时间（hhmmss）
    day: int  # 日
    month: int  # 月
    year: int  # 年
    local_zone_hours: int  # 本地时区小时
    local_zone_minutes: int  # 本地时区分钟


@dataclass
class GST:
    utc_time: str  # UTC时间字段
    rms: float  # 总体标准偏差
    semi_major_dev: float  # 椭圆长轴方向的标准差
    semi_minor_dev: float  # 椭圆短轴方向的标准差
    orientation: float  # 椭圆长轴方向与真北夹角（度）
    lat_std_dev: float  # 纬度标准差
    lon_std_dev: float  # 经度标准差
    alt_std_dev: float  # 高度标准差


class RtkBase(ABC):
    def __init__(self, config: RtkConfig) -> None:
        self.config = config
        self.id: int = config.id
        self.name: str = config.name
        self.ip: str = config.ip
        self.port: int = config.port
        self.topic: str = config.get_topic_str()
        self.retry_timeout: float = 3.0

    @abstractmethod
    def connect(self):
        """
        Connect to the RTK device.
        """
        pass

    @abstractmethod
    def close(self):
        """
        Disconnect from the RTK device.
        """
        pass

    @abstractmethod
    def read_data(self) -> pynmea2.QuerySentence | None:
        """
        Read data from the RTK device.
        """
        pass

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        pass
