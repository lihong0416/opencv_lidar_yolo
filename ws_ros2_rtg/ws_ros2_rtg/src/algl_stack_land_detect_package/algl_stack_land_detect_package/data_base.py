from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class LaserDetectInputData:
    device_id: int
    is_first_frame: bool
    object_height: float
    points: np.ndarray


@dataclass
class LaserDetectResult:
    state: int # 检测状态，0=未知、1=正常、2=遮挡、-1=无效
    distance: Any
    type: int # 0代表小车方向，1代表大车方向
    points: np.ndarray
    filtered_points: np.ndarray
    roi_x: tuple
    roi_y: tuple


@dataclass
class ContrainerStackDetectResult:
    is_valid: bool
    detect_results: dict[int, LaserDetectResult]