import cv2
import time
import math
import os
import random
import copy
import numpy as np
import traceback
from pathlib import Path
from queue import Empty, Full
from multiprocessing import Queue, Process
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
from algorithms_package.configs import config_det_side_safe
from algorithms_package.algl_utils.config_util import get_algl_config
from loguru import logger
from loguru._logger import Logger as _Logger
from algl_side_safety_package.process_utils.points2img import Points2Img
from algorithms_package.algl_utils.ImageProcess import ImageProcess
from algl_side_safety_package.process_utils.lift_detect_util import lift_detect
import open3d as o3d

class TruckLiftProcess(Process):
    def __init__(self, input_queue:Queue, lift_res_queue:Queue):
        super().__init__(daemon=True)
        self.ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
        self.input_queue = input_queue
        self.lift_res_queue = lift_res_queue
        self.is_save_debug: bool = True
        self.debug_save_path: str = "./node_logs/TruckLiftProcess/debug_data/"
    
    def run(self, ):
        self.logger: _Logger = logger.bind(module='TruckLiftProcess') # type: ignore
        log_format = "{time:HH:mm:ss.SSS} | {level:<6} | {function}:{line} - {message}"
        self.logger.add(
                sink=f"./node_logs/SideSafeProcess/SideSafeProcess.log",
                format=log_format,
                rotation="1 day",
                retention="30 days",
                level="INFO",
                filter=lambda record: record["extra"].get("module") == "TruckLiftProcess"
            )
        # self.side_safe_detector = YOLOv5Detector.from_config(config_det_side_safe)

        
        while True:               
            try:
                if self.input_queue.qsize() == 0:
                    time.sleep(0.05)
                    continue     

                lidar_id, pts, hoist_height = self.input_queue.get(timeout=0.05)
                
                lift_lidar_config = self.ALGL_CONFIG.LIFT_LIDAR_CONFIG[lidar_id]
                if lift_lidar_config is None:
                    self.logger.warning(f"lidar_id {lidar_id} has no lift_lidar_config!")
                    continue

                lifted, pts_roi, lift_height, counts = lift_detect(lidar_id, pts, lift_lidar_config, None, None, False, self.debug_save_path)

                self.logger.info(f"雷达编号：{lidar_id}，是否分离：{lifted}, ROI点数：{pts_roi.shape[0]}, 分离高度：{lift_height}, 吊具高度：{hoist_height:.2f}m")

                
                if lifted == 1:
                    
                    timestamp = time.time()
                    # Create filename with timestamp
                    filename = f'lidar_{lidar_id}_{timestamp}_{hoist_height}.pcd'
                    save_dir = os.path.join(self.debug_save_path, f"device_{lidar_id}")
                    os.makedirs(save_dir, exist_ok=True)
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
                    o3d.io.write_point_cloud(os.path.join(save_dir, filename), pcd)
            
                    
                if self.lift_res_queue.qsize() >= 4:
                    self.lift_res_queue.get(timeout=0.05)
                # 返回实际吊具高度 hoist_height，而不是分离高度 lift_height
                self.lift_res_queue.put((lidar_id, lifted, pts_roi, hoist_height, counts), timeout=0.05)
            except Empty:
                pass
            except Full:
                pass
            except Exception as e:
                self.logger.error(traceback.format_exc())