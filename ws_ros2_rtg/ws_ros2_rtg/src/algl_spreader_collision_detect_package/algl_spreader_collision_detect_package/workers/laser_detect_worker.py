from multiprocessing import Process, Queue
from queue import Empty, Full
import threading
import time
import traceback
from collections import deque
import numpy as np
from algorithms_package.algl_utils.config_util import get_algl_config
from loguru._logger import Logger as _Logger
from regex import P

from algl_spreader_collision_detect_package.utils.anti_bowling_detector_V2 import AntiBowlingDetector
from algl_spreader_collision_detect_package.utils.laser_save_service import LaserSaveService
from algl_spreader_collision_detect_package.data_base import SpreaderCollisionInputData, SpreaderCollisionOutputData, SpreaderCollisionWorkerContext, LaserDetectResult
from algorithms_package.configs.algl_config_base import AlglSpreaderCollisionDetectConfig

from rtg_common_package.loggers.logger_utils import bind_global_logger


class LaserDetectWorker(threading.Thread):
    """
        雷达检测Worker线程
    """
    def __init__(self, config: AlglSpreaderCollisionDetectConfig, context: SpreaderCollisionWorkerContext, logger: _Logger):
        super().__init__()
        self.ALGL_CONFIG: AlglSpreaderCollisionDetectConfig = config
        self.context = context

        self.logger: _Logger = logger

        self.device_detector_dict = {}

        self.debug_save_root = "./debug_img_save/spreader_collision"
        self.laser_save_service = None
        
        # 正式存数据相关变量（类似debug存图，只是判断条件不同：停止信号变化 vs 检测到信号）
        # 点云缓存：每个设备维护前后帧的点云数据（用于前后帧合并）
        self.device_points_cache: dict[int, deque] = {}  # 设备ID -> 点云队列（最多保存前后5帧）
        # 停止信号状态：记录每个设备上一次是否有停止信号（用于判断进入状态，一次进出只存取一次）
        self.device_has_stop_signal: dict[int, bool] = {}  # device_id -> 是否有停止信号
        # 停止信号时间戳：用于暂留机制（3秒确认离开）
        self.device_stop_signal_last_time: dict[int, float] = {}  # device_id -> 最后停止信号时间戳

    def find_detector(self, device_id: int):   
        if device_id in self.device_detector_dict:
            return self.device_detector_dict[device_id]
        else:
            config = self.ALGL_CONFIG.LIDAR_CONFIG.get(device_id, None)
            if config is None:
                raise ValueError(f"LIDAR device_id {device_id} config not found")
            
            angle_rad=config[1]
            translation9=config[0]
            need_mirror=config[2]
            anti_bowling_detector = AntiBowlingDetector(
                angle_rad=angle_rad, 
                translation9=translation9,
                roi_range=self.ALGL_CONFIG.ROI_RANGE,
                need_mirror=need_mirror)
            
            self.device_detector_dict[device_id] = anti_bowling_detector
            return anti_bowling_detector
        
    def run(self):
        """
        启动进程
        """
        try:
            sleep_seconds = 0.002

            self.laser_save_service = LaserSaveService(self.debug_save_root)
            self.laser_save_service.start()
            
            laser_map = {
                40: "L6",
                41: "L7",
                42: "L8",
                43: "L9",
                44: "L10",
                45: "L11",
            }
            while True:
                try:
                    try:
                        item: SpreaderCollisionInputData = self.context.input_queue.get(timeout=sleep_seconds)
                    except:
                        continue

                    device_id = item.device_id
                    points = item.points
                    height_type = 0
                    hoist_height = item.hoist_height
                    trolley_pos = item.trolley_pos

                    if item.task_object_height == 2.9:
                        height_type = 2
                    elif item.task_object_height == 2.6:
                        height_type = 1

                    array_data = points[:, :2]  # 只取前两列作为二维点
                    anti_bowling_detector = self.find_detector(device_id)
                    det_result = anti_bowling_detector.detect(device_id, array_data, height_type, hoist_height, trolley_pos)
                    
                    # 更新点云缓存（用于正式存数据，前后帧合并，类似debug存图）
                    if device_id not in self.device_points_cache:
                        self.device_points_cache[device_id] = deque(maxlen=5)
                    self.device_points_cache[device_id].append(det_result.points.copy())

                    process_result = SpreaderCollisionOutputData(
                        device_id=device_id,
                        device_name=laser_map.get(device_id, "Unknown"),
                        height_type=det_result.height_type,
                        hoist_height=det_result.hoist_height,
                        side_limit_signal=det_result.side_limit_signal,
                        side_stop_signal=det_result.side_stop_signal,
                        lower_limit_signal=det_result.lower_limit_signal,
                        lower_stop_signal=det_result.lower_stop_signal,
                    )

                    if self.context.output_queue.qsize() > 0:
                        try:
                            self.context.output_queue.get_nowait()  # 清空旧数据
                        except Exception as e:
                            pass
                    self.context.output_queue.put(process_result, timeout=sleep_seconds)

                    # print(f"雷达设备 {device_id} 检测结果: 侧面限速信号 {process_result.side_limit_signal}, 侧面停止信号 {process_result.side_stop_signal}, 起升向下限速信号 {process_result.lower_limit_signal}, 起升向下停止信号 {process_result.lower_stop_signal}")
                    if det_result.side_limit_signal > 0 or det_result.lower_limit_signal > 0 \
                        or det_result.side_stop_signal > 0 or det_result.lower_stop_signal > 0:
                        if self.ALGL_CONFIG.DEBUG: 
                            self.laser_save_service.save(det_result)
                    
                    # 正式存数据：检查停止信号变化（类似debug存图，只是判断条件不同）
                    has_stop_signal = det_result.side_stop_signal > 0 or det_result.lower_stop_signal > 0
                    old_has_stop = self.device_has_stop_signal.get(device_id, False)
                    current_time = time.time()
                    
                    # 状态变化检测：从无停止信号变为有停止信号（进入状态）
                    if has_stop_signal and not old_has_stop:
                        # 确定信号类型（优先side_stop，类似debug存图）
                        pref = "side_stop" if det_result.side_stop_signal > 0 else "lower_stop"
                        # 获取合并后的前后帧点云数据（类似debug存图）
                        if device_id in self.device_points_cache and len(self.device_points_cache[device_id]) > 0:
                            cache = self.device_points_cache[device_id]
                            combined_points = np.vstack(list(cache))
                            # 保存数据（类似debug存图，只是保存路径不同）
                            self.laser_save_service._save_collision_npy(
                                device_id, combined_points, det_result.hoist_height, pref
                            )
                        self.device_stop_signal_last_time[device_id] = current_time
                    
                    # 更新状态
                    self.device_has_stop_signal[device_id] = has_stop_signal
                    
                    # 暂留机制：如果有停止信号，更新时间戳；如果离开，检查是否超过3秒后清除状态
                    if has_stop_signal:
                        self.device_stop_signal_last_time[device_id] = current_time
                    elif old_has_stop and device_id in self.device_stop_signal_last_time:
                        if current_time - self.device_stop_signal_last_time[device_id] >= 3.0:
                            # 确认离开，清除状态
                            del self.device_stop_signal_last_time[device_id]
                except Full as e:
                    pass
                except Empty as e:
                    pass
                except Exception as e:
                    print(str(traceback.format_exc()))
                    pass
                finally:
                    time.sleep(sleep_seconds)
                    continue
            pass
        except Exception as e:
            print(f"雷达检测Worker线程异常退出: {e}")
            raise e