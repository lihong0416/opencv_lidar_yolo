from dataclasses import dataclass
from multiprocessing import Queue
from typing import Any, Optional

@dataclass
class PersonDetectInputData:
    """人员检测输入数据"""
    camera_id: str = ""
    image: Any = None
    area_code: Any = None
    detect_area: Any = None
    capture_time: Any = None

@dataclass
class PersonDetectOutputData:
    """人员检测输出数据"""
    camera_id: str = ""
    area_code: Any = ""
    has_object: bool = False
    has_person: bool = False # 仅指检测区检测到人员
    confidence: float = 0.0
    no_result: bool = False # 标识视野范围内未检测到任何目标
    processed_img: Any = None
    capture_time: Any = None
    flow_id: Any = None

@dataclass
class PersonGantryDetectInputData:
    """车道侧人员检测输入数据"""
    camera_id: str = ""
    image: Any = None
    area_codes: Any = None
    detect_areas: Any = None
    capture_time: float = 0

@dataclass
class PersonGantryDetectAreaOutputData:
    """车道侧人员检测区域输出数据"""
    camera_id: str = ""
    area_code: Any = ""
    track_id: Any = None
    has_object: bool = False
    has_person: bool = False # 仅指检测区检测到人员
    confidence: float = 0.0
    processed_img: Any = None
    capture_time: float = 0

@dataclass
class PersonGantryDetectOutputData:
    """车道侧人员检测输出数据，支持多区域返回"""
    camera_id: str = ""
    max_score: float = 0.0
    area_data: Optional[list[PersonGantryDetectAreaOutputData]] = None # 为空时标识模型未检测到任何目标
    flow_id: Any = None
    src_capture_time: float = 0
    rev_capture_time: float = 0
    capture_time: float = 0

@dataclass
class DetectBox:
    """检测框信息"""
    box: Any
    track_id: int
    class_id: int
    confidence: float

@dataclass
class DetectWorkerContext:
    """人员检测工作线程上下文"""
    camera_id: str
    worker_id : int
    input_queue: Queue
    output_queue: Queue