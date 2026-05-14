from collections import deque
import time
from loguru._logger import Logger as _Logger
from threading import Lock

from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from rtg_common_package.action_util import ActionUtil
from rtg_common_package.action_util import OnnxDetectionResult
from algl_side_safety_package.data_base import CabinSmashResult, DetectObject

from rtg_algorithm_interfaces.msg import FixedFrameId

class CabinSmashService:
    def __init__(self, config: AlglSideSafetyConfig, logger: _Logger, window_size:int = 3):
        self.config = config
        self.logger = logger

        self.window_size = window_size
        self.cabin_smash_result_map: dict[int, deque[CabinSmashResult]] = {}
        self.deque_lock = Lock()  # 线程锁

    def clear_cache(self):
        """清除检测结果缓存"""
        with self.deque_lock:
            self.cabin_smash_result_map.clear()

    def cabin_smash_process(self, result: OnnxDetectionResult, plc_spreader_size: str, truck_direction: str) -> CabinSmashResult:
        frame_id: FixedFrameId = result.frame_id
        device_id: int = result.device_id

        state: int = 0
        truck_offsets: list[tuple[float, float, float, float]] = []
        truck_heads: list[DetectObject] = []
        x_range_l, x_range_r = self.config.TRUCK_CABIN_SMASH_CONFIG[plc_spreader_size][device_id]
        for class_id, class_name, score, (x1, y1, x2, y2) in zip(result.class_ids, result.class_names, result.scores, result.bboxes):
            if class_name == "truck_head":
                match truck_direction:
                    case "left":
                        offset_right = self.config.TRUCK_CABIN_SMASH_MARGIN['right']
                        x2 += offset_right[device_id]
                    case "right":
                        offset_right = self.config.TRUCK_CABIN_SMASH_MARGIN['left']
                        x1 += offset_right[device_id]  
                    case _:
                        offset_right = self.config.TRUCK_CABIN_SMASH_MARGIN['none']
                        x2 += offset_right[device_id]
                        x1 += offset_right[device_id]

                if self._check_cabin_pos(x1, x2, x_range_l, x_range_r):
                    state = 1

                truck_offsets.append((x1, x2, x_range_l, x_range_r))
                truck_heads.append(DetectObject(
                    class_id=class_id,
                    class_name=class_name,
                    score=score,
                    bbox=(x1, y1, x2, y2)
                ))
        
        cabin_smash_result = CabinSmashResult(
            frame_id=frame_id,
            device_id=device_id,
            stamp_ns=result.stamp_ns,
            state=state,
            truck_offsets=truck_offsets,
            truck_heads=truck_heads
        )

        self._push_cabin_smash_result(device_id, cabin_smash_result)

        return cabin_smash_result

    def get_compact_result(self, device_id: int) -> CabinSmashResult:
        """获取检测的综合结果"""
        final_result = None
        with self.deque_lock:
            if self.cabin_smash_result_map.get(device_id) is None or len(self.cabin_smash_result_map[device_id]) == 0:
                final_result = None
            else:
                cabin_smash_results = self.cabin_smash_result_map[device_id]
                final_result = next((result for result in reversed(cabin_smash_results) if result.state == 1), None)

                if final_result is None and len(cabin_smash_results) > 0:
                    final_result = cabin_smash_results[-1]

        return final_result or CabinSmashResult(
            frame_id=FixedFrameId(),
            device_id=device_id,
            stamp_ns=time.time_ns(),
            state=0,
            truck_offsets=[],
            truck_heads=[]
        )
    
    def _push_cabin_smash_result(self, device_id: int, result: CabinSmashResult):
        with self.deque_lock:
            if device_id not in self.cabin_smash_result_map:
                self.cabin_smash_result_map[device_id] = deque(maxlen=self.window_size)
            
            self.cabin_smash_result_map[device_id].append(result)

    def _check_cabin_pos(self, x1, x2, x_range_l, x_range_r):
        ''' 判断检测到集卡车头范围 '''
        if (x_range_l < x1 < x_range_r) or (x_range_l < x2 < x_range_r):
            return True
        else:
            return False