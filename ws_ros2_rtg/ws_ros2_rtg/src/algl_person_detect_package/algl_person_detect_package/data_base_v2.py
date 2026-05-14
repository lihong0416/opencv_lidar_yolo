
from dataclasses import dataclass

import numpy as np
from rtg_algorithm_interfaces.msg import FixedFrameId

@dataclass
class RequestDebugImageData:
    device_id: int
    track_ids: list[int]
    class_names: list[str]
    scores: list[float]
    bboxes: list[tuple[int, int, int, int]]
    has_persons: list[bool]
    move_distances: list[float]
    detect_area: dict[int, np.ndarray]
    detect_area_result: dict[int, bool]


@dataclass
class RequestSaveAreaData:
    device_id: int
    area_code: int
    bboxes: list[tuple[int, int, int, int]]


@dataclass
class RequestSaveImageData:
    img_path: str
    datetime: int
    detect_area: dict[int, np.ndarray]
    area_result: list[RequestSaveAreaData]

@dataclass
class RequestImageData:
    frame_id: FixedFrameId
    save_data: RequestSaveImageData | None
    debug_data: RequestDebugImageData | None


@dataclass
class RequestSpreaderImageData:
    frame_id: FixedFrameId
    hoist_height: float
    save_data: RequestSaveImageData | None
    debug_data: RequestDebugImageData | None