import cv2
import time
import math
import os
import random
import copy
import numpy as np
import traceback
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

class SideSafeProcess(Process):
    def __init__(self, input_queue:Queue, lock_res_queue:Queue, ):
        super().__init__(daemon=True)
        self.ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
        self.input_queue = input_queue
        self.lock_res_queue = lock_res_queue
        self.pt2img_convter = Points2Img()
        self.image_process = ImageProcess()
        self.send_res = {14: "0", 15:"0", 16:"0", 17:"0"}

    def run(self, ):
        self.logger: _Logger = logger.bind(module='SideSafeProcess') # type: ignore
        log_format = "{time:HH:mm:ss.SSS} | {level:<6} | {function}:{line} - {message}"
        self.logger.add(
                sink=f"./node_logs/SideSafeProcess/SideSafeProcess.log",
                format=log_format,
                rotation="1 day",
                retention="30 days",
                level="INFO",
                filter=lambda record: record["extra"].get("module") == "SideSafeProcess"
            )
        self.side_safe_detector = YOLOv5Detector.from_config(config_det_side_safe)

        while True:
            if self.input_queue.qsize() == 0:
                time.sleep(0.05)
                continue            
            try:
                # int [14/15/16/17] | img | pts: np.array
                device_key, camera_id, img, pts = self.input_queue.get(timeout=0.05)

                img = self.image_process.rectify_frame(img, str(camera_id))  
                obj_list = self.side_safe_detector.infer([img])[0] 
                # print("obj_list", obj_list)
                if len(obj_list) > 0:
                    self._check_buton_lock(obj_list, device_key, img, pts)
                # else:
                #     # 没有检测结果，默认值即可
                #     lock_res_item = {
                #         'item':'container_lock',
                #         'state':0,
                #         'confident':0.0,
                #         'result':'0',
                #         'images':{
                #             'image': '',
                #             'datetime': 0}
                #     }
                #     self._put_lock_res(device_key, lock_res_item)
                # self.logger.info(f"key={device_key}, {pts.shape}, obj_list={obj_list}")
            except Empty:
                pass
            except:
                self.logger.error(traceback.format_exc())

    def _check_buton_lock(self, obj_list, device_key, img, pts:np.ndarray):
        '''
            图像识别结果与点云处理, 判断有无箱底锁并上传结果
        '''
        # 调试信息输入
        h, w = img.shape[:2]
        lock_cnt, lidar_lock_cnt = 0, 0

        save_dir = './debug_img_save/side_safety'
        os.makedirs(save_dir, exist_ok=True)

        # 点云处理
        crop_points = self.pt2img_convter._crop_point(device_key, pts)
        cam_img, lidar_img = copy.deepcopy(img), np.ones((h, w, 3), dtype=np.uint8)*255
        lidar_img = self.pt2img_convter.process_point2img(device_key, lidar_img, crop_points)

        for class_id, class_name, score, p1p2, oxywh in obj_list:        
            if class_name == "lock_button":
                lock_res_item = {
                    'item':'container_lock',
                    'state':1,
                    'confident':score,
                    'result':'1',
                    'images':{
                        'image': '',
                        'datetime': 0}
                }
                lock_cnt += 1
                x1, y1, x2, y2 = map(int, p1p2)
                cam_img = cv2.rectangle(cam_img, (x1, y1), (x2, y2), (0,0,255), 3)

                img_pth, time_stamp = self.image_process._save_yolo_img(obj_list, cam_img, "side_safe_butotn_lock", device_key)
                lock_res_item['images'] = {
                        'image': img_pth,
                        'datetime': time_stamp } 
                self._put_lock_res(device_key, lock_res_item)
                time.sleep(0.05)
            
                if random.random()<0.25: # 测试用, 模拟点云检测结果
                    lidar_lock_cnt += 1
                    # if self.send_res[device_key] == "0": # TODO 一次结果下对应的不重复存图
                    img_pth, time_stamp = self.image_process._save_yolo_img(obj_list, cam_img, "side_safe_butotn_lock", device_key)
                    lock_res_item['images'] = {
                            'image': img_pth,
                            'datetime': time_stamp } 
                    # 重复三次防止检测结果丢失
                    self._put_lock_res(device_key, lock_res_item)
                    time.sleep(0.05)
                    self._put_lock_res(device_key, lock_res_item)
                    time.sleep(0.05)
                    self._put_lock_res(device_key, lock_res_item)

                    inbox_points, inbox_pixels = self.pt2img_convter.get_points_in_box(device_key, crop_points, (x1, y1, x2, y2 ))
                    lidar_img = self.pt2img_convter.process_point2img(device_key, lidar_img, inbox_points, color_mode=False)
                    # # 效果强调的绘制，但用时长
                    # for i, pt in enumerate(inbox_pixels):
                    #     x, y = int(pt[0]), int(pt[1])
                    #     cv2.circle(lidar_img, (x, y), 3, (0,0,255), -1)
                    self.logger.warning(f"{len(crop_points)}, {len(inbox_points)}, {np.mean(inbox_points[:, 2])}, {len(inbox_pixels)}")  
                    
                    # 保存点云数据
                    if self.ALGL_CONFIG.DEBUG:
                        time_str = str(time.strftime("%m_%d_%H_%M_%S_")) + str(time.time_ns())[10:12] 
                        save_dir = './debug_img_save/side_safety/lock_pts'
                        os.makedirs(save_dir, exist_ok=True)
                        np.save(os.path.join(save_dir, f'L{device_key}_{time_str}'), crop_points)

            if class_name == "keyhole": # 绘制箱角区域
                x1, y1, x2, y2 = map(int, p1p2)
                lidar_img = cv2.rectangle(lidar_img, (x1, y1), (x2, y2), (255,0,0), 3)

        if lidar_lock_cnt > 0:
            self.logger.error("lidar {} lock cnt= {}".format(device_key, lidar_lock_cnt))

        # self.logger.warning("lidar {} lock cnt= {}".format(device_key, lidar_lock_cnt))
        # self.logger.warning("cam {} lock cnt= {}".format(device_key, lock_cnt))

        if lock_cnt > 0:
            map_loc = {14: "C14", 15: "C15", 16: "C16", 17: "C17"}
            self.logger.warning("cam {} lock cnt= {}".format(map_loc[device_key], lock_cnt))
        else:
            lock_res_item = {
                'item':'container_lock',
                'state':0,
                'confident':0.0,
                'result':'0',
                'images':{
                    'image': '',
                    'datetime': 0}
            }
            self._put_lock_res(device_key, lock_res_item)

        if self.ALGL_CONFIG.DEBUG:
            cv2.imwrite(os.path.join(save_dir, f"C_{device_key}.jpg"), cam_img)
            cv2.imwrite(os.path.join(save_dir, f"L_{device_key}.jpg"), lidar_img)

    def _put_lock_res(self, device_key, lock_res_item):
        try:
            self.send_res[device_key] = lock_res_item['result']
            self.lock_res_queue.put((device_key, lock_res_item), timeout=0.1)
        except Full:
            self.lock_res_queue.get(timeout=0.05)
            self.lock_res_queue.put((device_key, lock_res_item), timeout=0.1)  
        except Empty:
            self.lock_res_queue.put((device_key, lock_res_item), timeout=0.1)
        except:
            self.logger.error(traceback.format_exc())
