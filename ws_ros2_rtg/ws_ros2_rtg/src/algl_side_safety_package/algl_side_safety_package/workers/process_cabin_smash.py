import os
import cv2
import time
import math
import copy
import numpy as np
import traceback
from queue import Empty, Full
from multiprocessing import Queue, Process
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from algorithms_package.configs import config_det_side_cabin_v5
from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
from algorithms_package.algl_utils.config_util import get_algl_config
from loguru import logger
from loguru._logger import Logger as _Logger
from algorithms_package.algl_utils.ImageProcess import ImageProcess


class SideTruckCabinSmashProcess(Process):
    def __init__(self, input_queue:Queue, output_queue:Queue, ):
        super().__init__(daemon=True)
        self.ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
        self.input_queue: Queue = input_queue
        self.output_queue: Queue = output_queue
        self.plc_spreader_size: str = "45f"
        self.truck_direction: str = "none" # left / right / none
        self.c14_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.c15_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.c16_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险
        self.c17_state: int = 0 # 0: 无防砸风险 | 1 有防砸风险

        self.image_process = ImageProcess()
        
    def run(self, ):
        self.logger: _Logger = logger.bind(module='SideCabinSmashProcess') # type: ignore
        log_format = "{time:HH:mm:ss.SSS} | {level:<6} | {function}:{line} - {message}"
        self.logger.add(
                sink=f"./node_logs/SideCabinSmashProcess/SideCabinSmashProcess.log",
                format=log_format,
                rotation="1 day",
                retention="30 days",
                level="INFO",
                filter=lambda record: record["extra"].get("module") == "SideCabinSmashProcess"
            )
        
        self.cabin_detector = YOLOv5Detector.from_config(config_det_side_cabin_v5)
        
        while True:
            if self.input_queue.qsize() == 0:
                time.sleep(0.05)
                continue            
            try:
                img, camera_id, self.plc_spreader_size, self.truck_direction = self.input_queue.get(timeout=0.1) 

                img = self.image_process.rectify_frame(img, str(camera_id))  
                obj_lst = self.cabin_detector.infer([img])[0]
                # self.logger.info(f"cam-{camera_id}, truck_direction={self.truck_direction}, det res {len(obj_lst)}")
                
                # TRUCK_CABIN_SMASH_CONFIG - plc_spreader_size=20f/40f/45f camera_id=25/26/27/28 int
                x_range_l, x_range_r = self.ALGL_CONFIG.TRUCK_CABIN_SMASH_CONFIG[self.plc_spreader_size][camera_id]
                # self.logger.info(f"xrange= {x_range_l}:{x_range_r} = plc_spreader_size={self.plc_spreader_size} - camera_id={camera_id}")
                cam2state = {25:self.c14_state, 26:self.c15_state, 27:self.c16_state, 28:self.c17_state}
                cam2state[camera_id] = 0 # 单帧结果更新 NOTE 需要根据检测效果判断是否需要做连续判断
                if len(obj_lst) > 0:
                    for class_id, class_name, score, p1p2, oxywh in obj_lst:
                        x1, y1, x2, y2 = map(int, p1p2)
                        xo, yo, w, h = oxywh
                        if class_name == 'truck_head': 
                            # TODO truck_dir == right 可能开进来的车头加放光镜余量50cm对应约200像素
                            if self.truck_direction == "right":
                                offset_right = self.ALGL_CONFIG.TRUCK_CABIN_SMASH_MARGIN['right']
                                # offset_right = {25:240, 26:240, 27:0, 28:0}
                                x2 += offset_right[camera_id]
                            elif self.truck_direction == "left":
                                offset_right = self.ALGL_CONFIG.TRUCK_CABIN_SMASH_MARGIN['left']
                                # offset_right = {25:0, 26:0, 27:-240, 28:-240}
                                x1 += offset_right[camera_id]  
                            else:
                                offset_right = self.ALGL_CONFIG.TRUCK_CABIN_SMASH_MARGIN['none']
                                # offset_right = {25:240, 26:240, 27:-240, 28:-240}
                                x2 += offset_right[camera_id]
                                x1 += offset_right[camera_id]  
                                
                            # TODO truck_dir == left 确认  
                            if self.check_cabin_pos(x1, x2, x_range_l, x_range_r):
                                self.logger.warning(f"danger area det truck cabin, xpos={x1}-{x2}, xrange={x_range_l}-{x_range_r}, plc_spreader_size={self.plc_spreader_size} - camera_id={camera_id}")
                                cam2state[camera_id] = 1
                            if  (True or self.ALGL_CONFIG.DEBUG): # TODO 检测到防砸车头的故障
                                save_dir = './debug_img_save/side_safety/'
                                os.makedirs(save_dir, exist_ok=True)
                                debug_img = copy.deepcopy(img)
                                self._draw_detection_results(debug_img, x1, x2, x_range_l, x_range_r)
                                cv2.imwrite(os.path.join(save_dir, f'{camera_id}_truck_cabin_det.jpg'), debug_img)                
                self.output_queue.put_nowait((camera_id, cam2state[camera_id]))   
 
            except Empty:
                continue
                self.logger.error(traceback.format_exc())
            except Full:
                self.output_queue.get(timeout=0.05)
                self.output_queue.put((camera_id, cam2state[camera_id]), timeout=0.1)   
            except:
                self.logger.error(traceback.format_exc())
                continue
            finally:
                continue

    def _draw_detection_results(self, img, x1, x2, x_range_l, x_range_r):
        """在图像上绘制检测结果"""
        try:
            height, width = img.shape[:2]
            x1, x2 = max(x1, 0+1), min(x2, width-1) # 检查边界
            cv2.line(img, (x1, 0), (x1, height), (0, 255, 0), thickness=3)
            cv2.line(img, (x2, 0), (x2, height), (0, 255, 0), thickness=3)
            cv2.line(img, (x_range_l, 0), (x_range_l, height), (0, 0, 255), thickness=3)
            cv2.line(img, (x_range_r, 0), (x_range_r, height), (0, 0, 255), thickness=3)
        except Exception as e:
            self.logger.error(traceback.format_exc())

    def check_cabin_pos(self, x1, x2, x_range_l, x_range_r):
        ''' 判断检测到集卡车头范围 '''
        if (x_range_l < x1 < x_range_r) or (x_range_l < x2 < x_range_r):
            return True
        else:
            return False