from multiprocessing import Process
import os
from queue import Empty, Full, Queue
import threading
import time
import traceback
import matplotlib.pyplot as plt
import open3d as o3d
import numpy as np
from loguru import logger
from loguru._logger import Logger as _Logger

from algl_stack_land_detect_package.utils.laser_fusion_manager import LaserFusionManager
from algl_stack_land_detect_package.utils.container_stack_validator import ContainerStackValidator

from rtg_dao_package.entity import AlgorithmServiceConfig
from algorithms_package.algl_utils.config_util import get_algl_config
from algorithms_package.configs.algl_config_base import AlglStackLandDetectConfig

from algl_stack_land_detect_package.data_base import ContrainerStackDetectResult
from algl_stack_land_detect_package.utils.laser_save_service import LaserSaveService

from rtg_common_package.loggers.logger_utils import create_global_logger

from algl_stack_land_detect_package.data_base import LaserDetectInputData

class LaserDetectWorker(Process):
    """
        雷达检测Worker线程
    """
    def __init__(self, laser_input_queue, laser_output_queue, device_ids):
        super().__init__()     
        self.ALGL_CONFIG: AlglStackLandDetectConfig = get_algl_config()
        self.laser_input_queue = laser_input_queue
        self.laser_output_queue = laser_output_queue
        self.laser_fusion_manager = LaserFusionManager(5, device_ids)
        self.container_stack_validator = ContainerStackValidator(self.ALGL_CONFIG,device_ids)
        self.debug_save_root = "./data/rtg_pic"
        self.laser_save_service = None

    def init_logger(self):
        self.logger: _Logger = create_global_logger(
            log_format=self.ALGL_CONFIG.LOG_FORMAT,
            log_level=self.ALGL_CONFIG.LOG_LEVEL,
            log_sink=self.ALGL_CONFIG.LOG_SINK,
            log_rotation=self.ALGL_CONFIG.LOG_ROTATION,
            log_retention=self.ALGL_CONFIG.LOG_RETENTION
        )
    
    def run(self):
        """
        启动进程
        """
        try:
            self.init_logger()
            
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

            self.logger.info("雷达检测Worker线程启动")
            while True:
                try:
                    try:
                        item: LaserDetectInputData= self.laser_input_queue.get(timeout=sleep_seconds)
                    except:
                        continue

                    device_id = item.device_id
                    points = item.points
                    object_height = item.object_height

                    # 首帧到达时，清空缓存
                    if item.is_first_frame:
                        self.laser_fusion_manager.clear_cache()

                    fusion_result = self.laser_fusion_manager.add_point_cloud(device_id, points)
                    # 有融合结果才进行处理
                    if fusion_result is not None:
                        process_result: ContrainerStackDetectResult = self.container_stack_validator.is_valid(fusion_result, object_height)

                        log_txt = ""
                        for device_id, points in process_result.detect_results.items():
                            device_name = laser_map.get(device_id, f"Unknown({device_id})")
                            log_txt += f"\n\t{device_name}: distance={points.distance:.4f}"
                            if points.roi_x and len(points.roi_x) == 2 and points.roi_y and len(points.roi_y) == 2:
                                log_txt += f", roi_x=({points.roi_x[0]:.2f}, {points.roi_x[1]:.2f}), roi_y=({points.roi_y[0]:.2f}, {points.roi_y[1]:.2f})"
                        self.logger.info(f"\n叠箱质量检测结果: {process_result.is_valid} \n时间：{time.time()} \n箱高: {object_height} \n各雷达参数: {log_txt}")
                        
                        # 追求及时性：队列容量为1，直接替换最新数据
                        if self.laser_output_queue.qsize() > 0:
                            try:
                                self.laser_output_queue.get_nowait()  # 清空旧数据
                            except Exception as e:
                                pass

                        self.laser_output_queue.put(process_result, timeout=sleep_seconds)
                        
                        self.save_data(process_result)
                except Full:
                    pass
                except Empty:
                    pass
                except Exception as e:
                    print(str(traceback.format_exc()))
                    pass
                finally:
                    time.sleep(sleep_seconds)
                    continue
        except Exception as e:
            print(f"雷达检测Worker线程异常退出: {e}")
            if self.laser_save_service is not None:
                self.laser_save_service.stop()
            raise e
    
    def save_data(self, process_result: ContrainerStackDetectResult):
        """
        这里异步保存图片和点云数据
        """
        if self.laser_save_service is not None:
            # Debug模式保存
            if self.ALGL_CONFIG.DEBUG:
                self.laser_save_service.save(process_result)
            
            # 保存叠偏数据：每次触发叠偏检测时，保存当前时间戳的所有设备点云数据
            self.laser_save_service.save_stack_offset_npy(process_result)