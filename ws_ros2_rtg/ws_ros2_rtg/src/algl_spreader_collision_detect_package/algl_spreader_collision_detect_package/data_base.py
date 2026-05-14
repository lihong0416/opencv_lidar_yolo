from dataclasses import dataclass
from multiprocessing import Queue
from typing import Any
import numpy as np


@dataclass
class SpreaderCollisionWorkerContext:
    device_id: int
    worker_id : int
    input_queue: Queue
    output_queue: Queue


@dataclass
class SpreaderCollisionInputData:
    device_id: int
    task_object_height: float
    hoist_height: float
    trolley_pos: float
    points: np.ndarray

@dataclass
class SpreaderCollisionOutputData:
    device_id: int
    device_name: str
    height_type: int
    hoist_height: float
    side_limit_signal: int
    """侧面停止信号 0正常，1减速"""
    side_stop_signal: int
    """侧面停止信号 0正常，1停止"""
    lower_limit_signal: int
    """起升向下停止信号 0正常，1减速，2=轻微减速"""
    lower_stop_signal: int
    """起升向下停止信号 0正常，1停止"""


@dataclass
class LaserDetectResult:
    device_id: int
    points: np.ndarray
    transformed_pts: np.ndarray
    height_type: int
    hoist_height: float
    side_limit_signal: int
    """侧面停止信号 0正常，1减速"""
    side_stop_signal: int
    """侧面停止信号 0正常，1停止"""
    lower_limit_signal: int
    """起升向下停止信号 0正常，1减速，2=轻微减速"""
    lower_stop_signal: int
    """起升向下停止信号 0正常，1停止"""
    
@dataclass
class SpreaderCollisionDetectResult:
    stack_container_collision_row_limit: int = 0
    stack_container_collision_row_stop: int = 0
    stack_container_collision_bay_limit: int = 0
    stack_container_collision_bay_stop: int = 0
    stack_container_collision_hoist_stop: int = 0
    spreader_front_collision_distance: float = 0
    spreader_back_collision_distance: float = 0
    spreader_right_collision_distance: float = 0
    spreader_left_collision_distance: float = 0
    hoist_collision_distance: float = 0