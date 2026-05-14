from collections import defaultdict, deque
import time

from loguru._logger import Logger as _Logger
from threading import Lock

from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from ..data_base import TruckLiftResult, TruckLiftTrackData
from rtg_algorithm_interfaces.msg import FixedFrameId
from rtg_common_package.action_util import OnnxDetectionResult


class TruckLiftService:
    def __init__(self, config: AlglSideSafetyConfig, logger: _Logger, window_size: int = 3):
        self.algl_config = config
        self.logger = logger

        # 检测结果缓存窗口大小, 用于平滑结果，默认3帧
        self.window_size = window_size
        self.truck_lift_result_map: dict[int, deque[TruckLiftResult]] = {}
        self.deque_lock = Lock()  # 线程锁

        self.target_classes = {"outside_guide", "lock_body", "outside_guide_lock"}
        self.y_move_threshold_down = -30  # 向下位移阈值
        self.y_move_threshold_up = 130    # 向上位移阈值

        # 轨迹历史: {device_id: {track_id: [TruckLiftTrackData, ...]}}
        self.track_history: dict[int, dict[int, list[TruckLiftTrackData]]] = defaultdict(lambda: defaultdict(list))

    def clear_cache(self):
        """清除检测结果缓存与轨迹历史"""
        with self.deque_lock:
            self.truck_lift_result_map.clear()
            self.track_history.clear()

    def truck_lift_process(self, result: OnnxDetectionResult) -> TruckLiftResult:
        """基于track_id历史位移判定防吊起风险。state: 0=安全, 1=风险"""
        frame_id: FixedFrameId = result.frame_id
        device_id: int = result.device_id
        state: int = 0

        track_history = self.track_history[device_id]
        track_data_list = []
        for track_id, class_name, score, bbox in zip(result.track_ids, result.class_names, result.scores, result.bboxes):
            if track_id < 0:
                continue
            if class_name not in self.target_classes:
                continue

            x1, y1, x2, y2 = bbox
            xo = (x1 + x2) / 2
            yo = (y1 + y2) / 2

            history = track_history[int(track_id)]
            if not history:
                dis, y_min, y_max = 0.0, yo, yo
            else:
                first_point = history[0]
                dis = float(first_point.y) - yo
                y_min = min(first_point.y_min, yo)
                y_max = max(first_point.y_max, yo)

            track_data = TruckLiftTrackData(
                x=int(xo),
                y=int(yo),
                displacement=dis,
                y_min=y_min,
                y_max=y_max,
                class_name=class_name,
                track_id=int(track_id),
                score=score,
                bbox=bbox
            )

            track_data_list.append(track_data)
            history.append(track_data)

            if dis < self.y_move_threshold_down or dis > self.y_move_threshold_up:
                state = 1

        truck_lift_result = TruckLiftResult(
            frame_id=frame_id,
            device_id=device_id,
            stamp_ns=result.stamp_ns,
            state=state,
            tracks=track_data_list
        )

        self._push_truck_lift_result(device_id, truck_lift_result)
        return truck_lift_result

    def get_compact_result(self, device_id: int) -> TruckLiftResult:
        """获取检测的综合结果（窗口内优先取最近风险帧）。"""
        final_result = None
        with self.deque_lock:
            if self.truck_lift_result_map.get(device_id) is None or len(self.truck_lift_result_map[device_id]) == 0:
                final_result = None
            else:
                truck_lift_results = self.truck_lift_result_map[device_id]
                final_result = next((result for result in reversed(truck_lift_results) if len(result.tracks) > 0), None)

        return final_result or TruckLiftResult(
            frame_id=FixedFrameId(),
            device_id=device_id,
            stamp_ns=time.time_ns(),
            state=0,
            tracks=[]
        )

    def _push_truck_lift_result(self, device_id: int, truck_lift_result: TruckLiftResult):
        with self.deque_lock:
            if self.truck_lift_result_map.get(device_id) is None:
                self.truck_lift_result_map[device_id] = deque(maxlen=self.window_size)

            self.truck_lift_result_map[device_id].append(truck_lift_result)
