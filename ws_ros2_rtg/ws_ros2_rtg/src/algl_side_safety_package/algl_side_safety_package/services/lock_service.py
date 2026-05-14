from collections import deque
import time
from loguru._logger import Logger as _Logger
from threading import Lock

from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from rtg_common_package.action_util import ActionUtil
from rtg_common_package.action_util import OnnxDetectionResult
from algl_side_safety_package.data_base import LockResult, DetectObject, ImagePathData

from algorithms_package.algl_utils.ImageProcess import ImageProcess
from rtg_algorithm_interfaces.msg import FixedFrameId

class LockService:
    def __init__(self, config: AlglSideSafetyConfig, logger: _Logger, window_size:int = 3):
        self.algl_config = config
        self.logger = logger

        self.image_process = ImageProcess()

        # 检测结果缓存窗口大小, 用于平滑结果，默认3帧
        self.window_size = window_size
        self.lock_result_map: dict[int, deque[LockResult]] = {}
        self.deque_lock = Lock()  # 线程锁

        self.latest_image_path_data: dict[int, ImagePathData] = {}

    def clear_cache(self):
        """清除检测结果缓存"""
        with self.deque_lock:
            self.lock_result_map.clear()
            self.latest_image_path_data.clear()

    def lock_process(self, result: OnnxDetectionResult) -> LockResult:
        frame_id: FixedFrameId = result.frame_id
        device_id: int = result.device_id

        # TODO 雷达的处理暂时引入
        state: int = 0
        lock_buttons: list = []
        keyholes: list = []
        for class_id, class_name, score, (x1, y1, x2, y2) in zip(result.class_ids, result.class_names, result.scores, result.bboxes):
            if class_name == "lock_button":
                state = 1
                lock_buttons.append(DetectObject(
                    class_id=class_id,
                    class_name=class_name,
                    score=score,
                    bbox=(x1, y1, x2, y2)
                ))
            
            if class_name == "keyhole":
                keyholes.append(DetectObject(
                    class_id=class_id,
                    class_name=class_name,
                    score=score,
                    bbox=(x1, y1, x2, y2)
                ))

        image_path_data: ImagePathData | None = None
        if state == 1:
            if self.latest_image_path_data.get(device_id) is None:
                img_path, relative_img_path = self.image_process.generate_img_filename("side_safe_butotn_lock", str(result.device_id))
                image_path_data = ImagePathData(
                    img_path=img_path,
                    relative_img_path=relative_img_path,
                    datetime=int(result.stamp_ns / 1e6),
                )
                
                self.latest_image_path_data[device_id] = image_path_data
            else:
                image_path_data = self.latest_image_path_data[device_id]
        elif self.latest_image_path_data.get(device_id) is not None:
            self.latest_image_path_data.pop(device_id)

        lock_result = LockResult(
            frame_id=frame_id,
            device_id=device_id,
            stamp_ns=result.stamp_ns,
            state=state,
            lock_buttons=lock_buttons,
            keyholes=keyholes,
            image_path_data=image_path_data,
            lidar_key=None,
            lidar_pts=None,
            lidar_lock_buttons=[]
        )

        self._push_lock_result(device_id, lock_result)
        return lock_result

    def get_compact_result(self, device_id: int) -> LockResult:
        """获取检测的综合结果"""
        final_result = None
        with self.deque_lock:
            if self.lock_result_map.get(device_id) is None or len(self.lock_result_map[device_id]) == 0:
                final_result = None
            else:
                lock_results = self.lock_result_map[device_id]
                final_result = next((result for result in reversed(lock_results) if result.state == 1), None)

                if final_result is None and len(lock_results) > 0:
                    final_result = lock_results[-1]

        return final_result or LockResult(
            frame_id=FixedFrameId(),
            device_id=device_id,
            stamp_ns=time.time_ns(),
            state=0,
            lock_buttons=[],
            keyholes=[],
            image_path_data=None,
            lidar_key=None,
            lidar_pts=None,
            lidar_lock_buttons=[]
        )

    def _push_lock_result(self, device_id: int, lock_result: LockResult):
        with self.deque_lock:
            if self.lock_result_map.get(device_id) is None:
                self.lock_result_map[device_id] =  deque(maxlen=self.window_size)

            self.lock_result_map[device_id].append(lock_result)
