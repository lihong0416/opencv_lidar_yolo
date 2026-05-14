from dataclasses import dataclass
from typing import Any

import numpy as np
from rtg_algorithm_interfaces.msg import FixedFrameId

@dataclass
class DetectObject:
    class_id: int
    class_name: str
    score: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)

@dataclass
class ImagePathData:
    img_path: str
    relative_img_path: str
    datetime: int


@dataclass
class LockResult:
    frame_id: FixedFrameId
    device_id: int
    stamp_ns: int
    state: int  # 0=无锁钮、1=有锁钮
    lock_buttons: list[DetectObject]
    keyholes: list[DetectObject]
    image_path_data: ImagePathData | None  # 仅当state=1时才有值（仅在state=1首次变化时更新，一致维持到state=0），否则为None
    lidar_key: int | None
    lidar_pts: np.ndarray | None
    lidar_lock_buttons: list[DetectObject]


@dataclass
class CabinSmashResult:
    frame_id: FixedFrameId
    device_id: int
    stamp_ns: int
    state: int  # 0=无风险、1=有风险
    truck_offsets: list[tuple[float, float, float, float]]  # (x1, x2, x_range_l, x_range_r)
    truck_heads: list[DetectObject]



@dataclass
class TruckLiftTrackData:
    x: int  # 中心点x坐标
    y: int  # 中心点y坐标
    displacement: float  # 相对于轨迹起点的y轴位移
    y_min: float  # y轴最小值
    y_max: float  # y轴最大值
    class_name: str
    track_id: int
    score: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass
class TruckLiftResult:
    frame_id: FixedFrameId
    device_id: int
    stamp_ns: int
    state: int  # 0=无风险、1=有风险
    tracks: list[TruckLiftTrackData]


@dataclass
class TruckLiftLidarResult:
    frame_id: FixedFrameId
    device_id: int
    stamp_ns: int
    state: int  # 0=无风险、1=有风险
    lift_res_dict: tuple


@dataclass
class SideSafetyResult:
    lock_result: LockResult | None
    cabin_smash_result: CabinSmashResult | None
    truck_lift_result: TruckLiftResult | None
    truck_lift_lidar_result: TruckLiftLidarResult | None


@dataclass
class DebugImageData:
    device_id: str
    img: np.ndarray
    lock_result: LockResult | None
    cabin_smash_result: CabinSmashResult | None
    truck_lift_result: TruckLiftResult | None
