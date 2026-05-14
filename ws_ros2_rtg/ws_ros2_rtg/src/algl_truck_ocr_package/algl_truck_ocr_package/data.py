from dataclasses import dataclass, field
from enum import Enum
from multiprocessing import Queue
from typing import Any
import time

from algl_truck_detect_package.data_objects import TruckAlglResult
import numpy as np


class WorkerType(Enum):
    TRUCK_OCR_WORKER = 1
    TRUCK_CLS_WORKER = 2


@dataclass(slots=True)
class TruckOCRInputData:
    """集卡OCR、分类检测输入数据"""

    camera_id: str
    container_id: str
    container_fr: str
    image: np.ndarray | None = None
    capture_time: float = field(default_factory=time.time)


@dataclass(slots=True)
class TruckOCRResult:
    """集卡OCR、分类检测结果"""

    key: str
    value: TruckAlglResult = field(default_factory=TruckAlglResult)


@dataclass(slots=True)
class TruckOCROutputData:
    """集卡OCR、分类检测输出数据"""

    camera_id: str
    container_fr: str
    result_list: list[TruckOCRResult] = field(default_factory=list)
    capture_time: float = field(default_factory=time.time)


@dataclass(slots=True)
class DetectWorkerContext:
    """集卡OCR工作线程上下文"""

    camera_id: str
    worker_id: int
    worker_type: WorkerType
    input_queue: Queue
    output_queue: Queue

    def clear_queue(self):
        while not self.input_queue.empty():
            try:
                self.input_queue.get_nowait()
            except:
                break
        
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except:
                break

# 0=普通箱      1=冷藏箱  4=开顶箱     3=罐箱  5=框架箱   2=危险品箱  6=散货箱 99=其他
# DC普通集装箱, RC冷藏箱, OT开顶集装箱, TK罐箱, FR框架箱, FC平板集装箱
class ContainerTypeEnum(Enum):
    DC = "0"
    RC = "1"
    OT = "4"
    TK = "3"
    FR = "5"
    FC = "99"

    @classmethod
    def get_value_by_name(cls, name: str):
        member = cls.__members__.get(name)
        return member.value if member else "none"

@dataclass(slots=True)
class ContainerRecRes:
    container_fr: str = ""
    result_dict: dict[str, TruckAlglResult] = field(default_factory=lambda: {
                "container_code": TruckAlglResult(),
                "container_iso": TruckAlglResult(),
                "container_type": TruckAlglResult(),
            })