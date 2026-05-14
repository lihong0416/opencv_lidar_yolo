import threading
from algorithms_package.configs.algl_config_base import AlglStackLandDetectConfig
from rtg_common_package import plc_utils
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from algl_stack_land_detect_package.workers.laser_detect_worker import LaserDetectWorker
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from algorithms_package.algorithms.yolov8.predictor.kpt_predictor import YOLOv8Pose
from algorithms_package.algorithms.yolov8.predictor.det_predictor import YOLOv8Det
from algorithms_package.configs import config_det_stackland_v8, config_kpt_cntr_corner
import rclpy
from sensor_msgs.msg import PointCloud2, PointCloud
from sensor_device_interfaces.msg import CameraMsg
from rtg_algorithm_interfaces.msg import StackLandDetMsg
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
import cv2
from std_msgs.msg import Header
from queue import Empty, Full
import time
from rtg_common_package.base.camera_base import FrameStruct
from rclpy.qos import qos_profile_sensor_data
import os
from algorithms_package.algl_utils.ImageProcess import ImageProcess
import traceback
import copy
import numpy as np
from datetime import datetime
from multiprocessing import Queue, Process
from .utils.land_detect_helper import find_land_corner

class StackLandImageProcess(Process):
    def __init__(self, input_queue:Queue, output_queue:Queue, worker_id:int, ALGL_CONFIG: AlglStackLandDetectConfig):
        super().__init__(daemon=True)
        self.ALGL_CONFIG: AlglStackLandDetectConfig = ALGL_CONFIG
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.worker_id = worker_id          
        self.cam2pos = ALGL_CONFIG.CAM_2_POS

        self.LU_res = {
            'img': None,
            "res_img": None,
            'up_corner':[],
            'down_corner':[],
            'lock':[],
            'line':[],
        }        

        self.LD_res = {
            'img': None,
            "res_img": None,
            'up_corner':[],
            'down_corner':[],
            'lock':[],
            'line':[],
        }

        self.RU_res = {
            'img': None,
            "res_img": None,
            'up_corner':[],
            'down_corner':[],
            'lock':[],
            'line':[],
        }   

        self.RD_res = {
            'img': None,
            "res_img": None,
            'up_corner':[],
            'down_corner':[],
            'lock':[],
            'line':[],
        }     

        self.res_match = {
            "15": self.LD_res,
            "16": self.RD_res,
            "17": self.RU_res,
            "18": self.LU_res,
        }   

    def run(self, ):
        self.stack_land_detector = YOLOv8Det.from_config(config_det_stackland_v8) 
        self.corner_kpts_predictor = YOLOv8Pose.from_config(config_kpt_cntr_corner)
        print("init start")
        tik = time.time()
        while True:
            if self.input_queue.qsize() == 0:
                time.sleep(0.05)
                # print(self.worker_id, "len == 0")
                continue
            try:

                (img, cam_id, task) = self.input_queue.get(timeout=0.1)     

                # print("cal data", self.worker_id, cam_id, self.input_queue.qsize(), task, tik, time.time()-tik)
                # tik = time.time()           
                # time.sleep(0.04)
                # continue

                if task == "bbox":
                    res = self.stack_land_detector.infer(img)[0]
                    boxes = res.boxes.data.cpu().numpy() # type: ignore
                    # print(boxes)
                    # self._boxes_process(boxes, cam_id)

                    # 新箱角识别方案，未应用
                    self._boxes_process_new(img, boxes, cam_id)
                    
                    if self.ALGL_CONFIG.DEBUG:                       
                        self.res_match[cam_id]["res_img"] = res.plot(line_width=3,)  
                        self.res_match[cam_id]['img'] = img  

                elif task == "kpts":
                    # 非首层放箱
                    area_dict = {'15': [560, 0, 1360, 960],   # x1, y1, x2, y2
                                    '16': [550, 0, 1350, 920],
                                    '17': [580, 160, 1380, 1080],
                                    '18': [540, 150, 1340, 1080]}
                    crop_x1 = area_dict[cam_id][0]
                    crop_y1 = area_dict[cam_id][1]
                    crop_x2 = area_dict[cam_id][2]
                    crop_y2 = area_dict[cam_id][3]
                    origin_img = img.copy()
                    crop_img = img[crop_y1:crop_y2, crop_x1:crop_x2]

                    # res = self.corner_kpts_predictor.infer(img)[0]
                    res = self.corner_kpts_predictor.infer(crop_img)[0]
                    if len(res) == 0:
                        continue
                    # TODO 未检测到的判断
                    points = res.keypoints.data.cpu().numpy()[0] # type: ignore
                    # self._kpts_process(points, cam_id)
                    self._kpts_process_crop(points, cam_id, crop_x1, crop_y1)
                    
                    if self.ALGL_CONFIG.DEBUG:
                        # self.res_match[cam_id]["res_img"] = res.plot(line_width=3,)   
                        # self.res_match[cam_id]['img'] = img
                        img[crop_y1:crop_y2, crop_x1:crop_x2] = res.plot(line_width=3,)
                        self.res_match[cam_id]["res_img"] = img   
                        self.res_match[cam_id]['img'] = origin_img             

                else:
                    print("unkwon task /{}/".format(task))

                if self.ALGL_CONFIG.DEBUG:
                    self._debug_img_save()
            except Empty:
                # print(self.worker_id, "Empty img queue")
                continue
            except:
                traceback.print_exc()
                continue
            finally:
                continue
            
    
    # def _boxes_process(self, boxes, cam_id: str):
    #     line_res_lst = []
    #     lock_res_lst = []
    #     target = None
        
    #     for x1, y1, x2, y2, score, cls_id in boxes:
    #         # {0: 'box_lane', 1: 'locks', 2: 'target'}
    #         cx, cy = 0.5*(x1+x2), 0.5*(y1+y2)
    #         w, h = abs(x2-x1), abs(y2-y1)
    #         if cls_id ==  1: # 'locks':
    #             lock_res_lst.append([cx, cy, w, h, score])
    #         elif cls_id ==  0: # 'box_lane':
    #             if score > 0.85:
    #                 line_res_lst.append([cx, cy, w, h, score])
    #         elif cls_id ==  2: #  'target':
    #             # TODO 判断target在roi范围
    #             if score > 0.85:
    #                 target = [cx, cy, w, h, score]
        
    #     # if target is not None: # 按整个黑块删除元素
    #     #     target_x_lower, target_x_uper = target[0]-target[2]-50, target[0]+target[2]+50
    #     #     target_y_lower, target_y_uper = target[1]-target[3]-50, target[1]+target[3]+50
    #     #     for i in range(len(line_res_lst)):
    #     #         if (len(line_res_lst[i]) > 0) and  (not(target_x_lower < line_res_lst[i][0] < target_x_uper)) or (not(target_y_lower< line_res_lst[i][1] < target_y_uper)):
    #     #             del line_res_lst[i]           
  
    #     line_corner = None
    #     lock_corner = None

    #     if len(line_res_lst) < 2:
    #         # 箱角线少于两个，认为识别出错
    #         line_pos = None
    #     else:
    #         # 通用排序：按x从大到小排（右边在前）
    #         sorted_line_x_lst = sorted(line_res_lst, key=lambda x: x[0], reverse=True)
            
    #         if self.cam2pos[cam_id] == 'LU':
    #             # 左上取右下：x最大前两个中 y 最大的
    #             if len(sorted_line_x_lst) > 2:
    #                 sorted_line_y_lst = sorted(sorted_line_x_lst[:2], key=lambda x: x[1], reverse=True)
    #                 line_pos = sorted_line_y_lst[0]
    #             else: # 两个取右侧
    #                 line_pos = sorted_line_x_lst[0]
    #             line_corner_x = int(line_pos[0] - (line_pos[2] / 2))
    #             line_corner_y = int(line_pos[1] - (line_pos[3] / 2))
    #             line_corner = tuple([line_corner_x, line_corner_y])               
    #             # if line_corner_x < (target[0]-30):
    #             #     line_corner = None

    #         elif self.cam2pos[cam_id] == 'LD':
    #             if len(sorted_line_x_lst) > 2: # 有四个，左下取右上：x最大前两个中 y 最小的
    #                 sorted_line_y_lst = sorted(sorted_line_x_lst[:2], key=lambda x: x[1])
    #                 line_pos = sorted_line_y_lst[0]
    #             else: # 两个取右侧
    #                 line_pos = sorted_line_x_lst[0]
    #             line_corner_x = int(line_pos[0] - (line_pos[2] / 2))
    #             line_corner_y = int(line_pos[1] + (line_pos[3] / 2))
    #             line_corner = tuple([line_corner_x, line_corner_y])
    #             # if line_corner_x < (target[0]-30):
    #             #     line_corner = None

    #         elif self.cam2pos[cam_id] == 'RU':
    #             if len(sorted_line_x_lst) > 2: # 有四个，右上取左下：x最小前两个中 y 最大的
    #                 sorted_line_y_lst = sorted(sorted_line_x_lst[-2:], key=lambda x: x[1], reverse=True)
    #                 line_pos = sorted_line_y_lst[0]
    #             else:# 有两个，取左侧一个
    #                 line_pos = sorted_line_x_lst[-1]
    #             line_corner_x = int(line_pos[0] + (line_pos[2] / 2))
    #             line_corner_y = int(line_pos[1] - (line_pos[3] / 2))
    #             line_corner = tuple([line_corner_x, line_corner_y])
    #             # if line_corner_x > (target[0]+30):
    #             #     line_corner = None

    #         elif self.cam2pos[cam_id] == 'RD':
    #             if len(sorted_line_x_lst) > 2:
    #             # 有四个，右下取左上：x最小前两个中 y 最小的
    #                 sorted_line_y_lst = sorted(sorted_line_x_lst[-2:], key=lambda x: x[1])
    #                 line_pos = sorted_line_y_lst[0]
    #             else: # 有两个，取左侧一个
    #                 line_pos = sorted_line_x_lst[-1]
    #             line_corner_x = int(line_pos[0] + (line_pos[2] / 2))
    #             line_corner_y = int(line_pos[1] + (line_pos[3] / 2))
    #             line_corner = tuple([line_corner_x, line_corner_y])
    #             # if line_corner_x > (target[0]+30):
    #             #     line_corner = None

    #     if self.cam2pos[cam_id] == 'LU':
    #         # 锁孔置信度从大到小排序
    #         if len(lock_res_lst) > 0:
    #             sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
    #             lock_pos = sorted_lock_res_lst[0]
    #             lock_corner_x = int(lock_pos[0] - (lock_pos[2] / 2))
    #             lock_corner_y = int(lock_pos[1] - (lock_pos[3] / 2))
    #             lock_corner = tuple([lock_corner_x, lock_corner_y])

    #     elif self.cam2pos[cam_id] == 'LD':
    #         # 锁孔置信度从大到小排序
    #         if len(lock_res_lst) > 0:
    #             sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
    #             lock_pos = sorted_lock_res_lst[0]
    #             lock_corner_x = int(lock_pos[0] - (lock_pos[2] / 2))
    #             lock_corner_y = int(lock_pos[1] + (lock_pos[3] / 2))
    #             lock_corner = tuple([lock_corner_x, lock_corner_y])

    #     elif self.cam2pos[cam_id] == 'RU':
    #         # 锁孔置信度从大到小排序
    #         if len(lock_res_lst) > 0:
    #             sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
    #             lock_pos = sorted_lock_res_lst[0]
    #             lock_corner_x = int(lock_pos[0] + (lock_pos[2] / 2))
    #             lock_corner_y = int(lock_pos[1] - (lock_pos[3] / 2))
    #             lock_corner = tuple([lock_corner_x, lock_corner_y])

    #     elif self.cam2pos[cam_id] == 'RD':
    #         # 锁孔置信度从大到小排序
    #         if len(lock_res_lst) > 0:
    #             sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
    #             lock_pos = sorted_lock_res_lst[0]
    #             lock_corner_x = int(lock_pos[0] + (lock_pos[2] / 2))
    #             lock_corner_y = int(lock_pos[1] + (lock_pos[3] / 2))
    #             lock_corner = tuple([lock_corner_x, lock_corner_y])                    
    #     # print(cam_id, lock_res_lst, sorted_lock_res_lst, lock_corner)
    #     if lock_corner is not None:
    #         # self.lstm_input['corner'][self.cam2pos[cam_id]].append(corner_pos)
    #         self.res_match[cam_id]['lock'] = tuple([lock_corner[0], lock_corner[1]])
    #     else:
    #         self.res_match[cam_id]['lock'] = tuple([])

    #     if line_corner is not None:
    #         # self.lstm_input['line'][self.cam2pos[cam_id]].append(line_corner)
    #         self.res_match[cam_id]['line'] = tuple([line_corner[0], line_corner[1]])
    #     else:
    #         self.res_match[cam_id]['line'] = tuple([])
        
    #     self.res_match[cam_id]["up_corner"] = tuple([])
    #     self.res_match[cam_id]["down_corner"] = tuple([]) 

    #     if self.output_queue.qsize() > 2:
    #         self.output_queue.get(timeout=0.1)
    #     self.output_queue.put((cam_id, self.res_match[cam_id]), timeout=0.1)


    # TODO 有问题可以选择上面的 _boxes_process ; 输入20/40尺信息
    def _boxes_process(self, boxes, cam_id: str , spreader_20_tag = True):
        line_res_lst = []
        lock_res_lst = []
        target = None
        # print(self.plc_info.spreader_20f)

        # 模型会识别 0: 箱角线 box_lane    1 : 锁孔 locks   2 : 箱角线区域 target

        for x1, y1, x2, y2, score, cls_id in boxes:
            # {0: 'box_lane', 1: 'locks', 2: 'target'}
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            w, h = abs(x2 - x1), abs(y2 - y1)
            if cls_id == 1:  # 'locks':
                lock_res_lst.append([cx, cy, w, h, score])
            elif cls_id == 0:  # 'box_lane':
                if score > 0.85:
                    line_res_lst.append([cx, cy, w, h, score])
            elif cls_id == 2:  # 'target':
                # TODO 判断target在roi范围
                if score > 0.85:
                    target = [cx, cy, w, h, score]

        # if target is not None:
        #     target_x_lower, target_x_uper = target[0] - target[2] - 50, target[0] + target[2] + 50
        #     target_y_lower, target_y_uper = target[1] - target[3] - 50, target[1] + target[3] + 50

        # 有 1、2、3(4个只识别出3个）、4 个箱角线的情况

        
        # if target is not None: # 按整个黑块删除元素
        #     target_x_lower, target_x_uper = target[0]-target[2]-50, target[0]+target[2]+50
        #     target_y_lower, target_y_uper = target[1]-target[3]-50, target[1]+target[3]+50
        #     for i in range(len(line_res_lst)):
        #         if (len(line_res_lst[i]) > 0) and \
        #             (not(target_x_lower < line_res_lst[i][0] < target_x_uper)) \
        #             or (not(target_y_lower< line_res_lst[i][1] < target_y_uper)):
        #             del line_res_lst[i]           
  
        line_corner = None
        lock_corner = None

        if target == None:
            return

        # 识别出一个箱角线 的情况
        if len(line_res_lst) == 1 and len(target) > 0:
            if self.cam2pos[cam_id] == 'LU':
                line_corner_x = int(line_res_lst[0][0] - (line_res_lst[0][2]/ 2))
                line_corner_y = int(line_res_lst[0][1] - (line_res_lst[0][3]/ 2))
                line_corner = tuple([line_corner_x, line_corner_y])

            if self.cam2pos[cam_id] == 'LD':
                line_corner_x = int(line_res_lst[0][0] - (line_res_lst[0][2] / 2))
                line_corner_y = int(line_res_lst[0][1] + (line_res_lst[0][3] / 2))
                line_corner = tuple([line_corner_x, line_corner_y])

            if self.cam2pos[cam_id] == 'RU':
                line_corner_x = int(line_res_lst[0][0] + (line_res_lst[0][2] / 2))
                line_corner_y = int(line_res_lst[0][1] - (line_res_lst[0][3] / 2))
                line_corner = tuple([line_corner_x, line_corner_y])

            if self.cam2pos[cam_id] == 'RD':
                line_corner_x = int(line_res_lst[0][0] + (line_res_lst[0][2] / 2))
                line_corner_y = int(line_res_lst[0][1] + (line_res_lst[0][3] / 2))
                line_corner = tuple([line_corner_x, line_corner_y])

        # 识别出两个箱角线的情况
        if len(line_res_lst) == 2 and len(target) > 0:

            # 判断是箱角线 上下排列 还是 左右排列
            if target[2] > target[3]:
                # 左右排列
                # 通用排序：  x小的在前
                sorted_line_x_lst = sorted(line_res_lst, key=lambda x: x[0], reverse=False)

                if self.cam2pos[cam_id] == 'LU':
                    line_corner_x = int(sorted_line_x_lst[1][0] - (sorted_line_x_lst[1][2] / 2))
                    line_corner_y = int(sorted_line_x_lst[1][1] - (sorted_line_x_lst[1][3] / 2))
                    line_corner = tuple([line_corner_x, line_corner_y])

                if self.cam2pos[cam_id] == 'LD':
                    line_corner_x = int(sorted_line_x_lst[1][0] - (sorted_line_x_lst[1][2] / 2))
                    line_corner_y = int(sorted_line_x_lst[1][1] + (sorted_line_x_lst[1][3] / 2))
                    line_corner = tuple([line_corner_x, line_corner_y])

                if self.cam2pos[cam_id] == 'RU':
                    line_corner_x = int(sorted_line_x_lst[0][0] + (sorted_line_x_lst[0][2] / 2))
                    line_corner_y = int(sorted_line_x_lst[0][1] - (sorted_line_x_lst[0][3] / 2))
                    line_corner = tuple([line_corner_x, line_corner_y])

                if self.cam2pos[cam_id] == 'RD':
                    line_corner_x = int(sorted_line_x_lst[0][0] + (sorted_line_x_lst[0][2] / 2))
                    line_corner_y = int(sorted_line_x_lst[0][1] + (sorted_line_x_lst[0][3] / 2))
                    line_corner = tuple([line_corner_x, line_corner_y])

            if target[2] < target[3]:
                # 上下排列
                # 通用排序：  y小的在前
                sorted_line_x_lst = sorted(line_res_lst, key=lambda x: x[1], reverse=False)

                if self.cam2pos[cam_id] == 'LU':
                    line_corner_x = int(sorted_line_x_lst[1][0] - (sorted_line_x_lst[1][2] / 2))
                    line_corner_y = int(sorted_line_x_lst[1][1] - (sorted_line_x_lst[1][3] / 2))
                    line_corner = tuple([line_corner_x, line_corner_y])

                if self.cam2pos[cam_id] == 'LD':
                    line_corner_x = int(sorted_line_x_lst[0][0] - (sorted_line_x_lst[0][2] / 2))
                    line_corner_y = int(sorted_line_x_lst[0][1] + (sorted_line_x_lst[0][3] / 2))
                    line_corner = tuple([line_corner_x, line_corner_y])

                if self.cam2pos[cam_id] == 'RU':
                    line_corner_x = int(sorted_line_x_lst[1][0] + (sorted_line_x_lst[1][2] / 2))
                    line_corner_y = int(sorted_line_x_lst[1][1] - (sorted_line_x_lst[1][3] / 2))
                    line_corner = tuple([line_corner_x, line_corner_y])

                if self.cam2pos[cam_id] == 'RD':
                    line_corner_x = int(sorted_line_x_lst[0][0] + (sorted_line_x_lst[0][2] / 2))
                    line_corner_y = int(sorted_line_x_lst[0][1] + (sorted_line_x_lst[0][3] / 2))
                    line_corner = tuple([line_corner_x, line_corner_y])


        #  识别出三个箱角线的情况  --- 本来应该有4个 ， 但是被遮住了一个或者漏识别了一个
        if len(line_res_lst) == 3:
            # line_corner 保持 None
            pass

        #  识别出4个箱角线的情况
        if len(line_res_lst) == 4 and len(target) > 0:

            target_x = target[0]
            target_y = target[1]

            if self.cam2pos[cam_id] == 'LU':
                # 右下 box_lane

                for qq in range(4):
                    if line_res_lst[qq][0] > target_x and line_res_lst[qq][1] > target_y:
                        # box_lane 左上角
                        line_corner_x = int(line_res_lst[qq][0] - (line_res_lst[qq][2] / 2))
                        line_corner_y = int(line_res_lst[qq][1] - (line_res_lst[qq][3] / 2))
                        line_corner = tuple([line_corner_x, line_corner_y])


            if self.cam2pos[cam_id] == 'LD':
                # 右上
                for qq in range(4):
                    if line_res_lst[qq][0] > target_x and line_res_lst[qq][1] < target_y:
                        # box_lane 左下角
                        line_corner_x = int(line_res_lst[qq][0] - (line_res_lst[qq][2] / 2))
                        line_corner_y = int(line_res_lst[qq][1] + (line_res_lst[qq][3] / 2))
                        line_corner = tuple([line_corner_x, line_corner_y])

            if self.cam2pos[cam_id] == 'RU':
                # 左下
                for qq in range(4):
                    if line_res_lst[qq][0] < target_x and line_res_lst[qq][1] > target_y:
                        # box_lane 右上
                        line_corner_x = int(line_res_lst[qq][0] + (line_res_lst[qq][2] / 2))
                        line_corner_y = int(line_res_lst[qq][1] - (line_res_lst[qq][3] / 2))
                        line_corner = tuple([line_corner_x, line_corner_y])


            if self.cam2pos[cam_id] == 'RD':
                # 左上
                for qq in range(4):
                    if line_res_lst[qq][0] < target_x and line_res_lst[qq][1] < target_y:
                        # box_lane 右上
                        line_corner_x = int(line_res_lst[qq][0] + (line_res_lst[qq][2] / 2))
                        line_corner_y = int(line_res_lst[qq][1] + (line_res_lst[qq][3] / 2))
                        line_corner = tuple([line_corner_x, line_corner_y])

        # 0929 添加 ：
        # 如果漏识别导致位置偏移过大，不返回该相机的箱角
        if self.cam2pos[cam_id] == 'LU' and line_corner != None:
            # 上箱箱角的像素坐标
            if spreader_20_tag:
                point_x = 946
                point_y = 561
            if not spreader_20_tag:
                point_x = 939
                point_y = 560

            distance = (point_x-line_corner[0])*(point_x-line_corner[0]) + (point_y-line_corner[1])*(point_y-line_corner[1])
            dist_thres = 200 *200
            if distance > dist_thres:
                line_corner = None

        if self.cam2pos[cam_id] == 'LD' and line_corner != None:
            # 上箱箱角的像素坐标
            if spreader_20_tag:
                point_x = 962
                point_y = 479
            if not spreader_20_tag:
                point_x = 955
                point_y = 487
            distance = (point_x-line_corner[0])*(point_x-line_corner[0]) + (point_y-line_corner[1])*(point_y-line_corner[1])
            dist_thres = 200 *200
            if distance > dist_thres:
                line_corner = None

        if self.cam2pos[cam_id] == 'RU' and line_corner != None:
            # 上箱箱角的像素坐标
            if spreader_20_tag:
                point_x = 977
                point_y = 557
            if not spreader_20_tag:
                point_x = 990
                point_y = 555
            distance = (point_x-line_corner[0])*(point_x-line_corner[0]) + (point_y-line_corner[1])*(point_y-line_corner[1])
            dist_thres = 200 *200
            if distance > dist_thres:
                line_corner = None

        if self.cam2pos[cam_id] == 'RD' and line_corner != None:
            # 上箱箱角的像素坐标
            if spreader_20_tag:
                point_x = 965
                point_y = 559
            if not spreader_20_tag:
                point_x = 986
                point_y = 560
            distance = (point_x-line_corner[0])*(point_x-line_corner[0]) + (point_y-line_corner[1])*(point_y-line_corner[1])
            dist_thres = 200 *200
            if distance > dist_thres:
                line_corner = None

        # 0918 ： 锁孔的逻辑未做任何改动
        if self.cam2pos[cam_id] == 'LU':
            # 锁孔置信度从大到小排序
            if len(lock_res_lst) > 0:
                sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
                lock_pos = sorted_lock_res_lst[0]
                lock_corner_x = int(lock_pos[0] - (lock_pos[2] / 2))
                lock_corner_y = int(lock_pos[1] - (lock_pos[3] / 2))
                lock_corner = tuple([lock_corner_x, lock_corner_y])

        elif self.cam2pos[cam_id] == 'LD':
            # 锁孔置信度从大到小排序
            if len(lock_res_lst) > 0:
                sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
                lock_pos = sorted_lock_res_lst[0]
                lock_corner_x = int(lock_pos[0] - (lock_pos[2] / 2))
                lock_corner_y = int(lock_pos[1] + (lock_pos[3] / 2))
                lock_corner = tuple([lock_corner_x, lock_corner_y])

        elif self.cam2pos[cam_id] == 'RU':
            # 锁孔置信度从大到小排序
            if len(lock_res_lst) > 0:
                sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
                lock_pos = sorted_lock_res_lst[0]
                lock_corner_x = int(lock_pos[0] + (lock_pos[2] / 2))
                lock_corner_y = int(lock_pos[1] - (lock_pos[3] / 2))
                lock_corner = tuple([lock_corner_x, lock_corner_y])

        elif self.cam2pos[cam_id] == 'RD':
            # 锁孔置信度从大到小排序
            if len(lock_res_lst) > 0:
                sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
                lock_pos = sorted_lock_res_lst[0]
                lock_corner_x = int(lock_pos[0] + (lock_pos[2] / 2))
                lock_corner_y = int(lock_pos[1] + (lock_pos[3] / 2))
                lock_corner = tuple([lock_corner_x, lock_corner_y])
                # print(cam_id, lock_res_lst, sorted_lock_res_lst, lock_corner)
        if lock_corner is not None:
            # self.lstm_input['corner'][self.cam2pos[cam_id]].append(corner_pos)
            self.res_match[cam_id]['lock'] = tuple([lock_corner[0], lock_corner[1]])
        else:
            self.res_match[cam_id]['lock'] = tuple([])

        if line_corner is not None:
            # self.lstm_input['line'][self.cam2pos[cam_id]].append(line_corner)
            self.res_match[cam_id]['line'] = tuple([line_corner[0], line_corner[1]])
        else:
            self.res_match[cam_id]['line'] = tuple([])

        self.res_match[cam_id]["up_corner"] = tuple([])
        self.res_match[cam_id]["down_corner"] = tuple([])

        if self.output_queue.qsize() > 2:
            self.output_queue.get(timeout=0.1)
        self.output_queue.put((cam_id, self.res_match[cam_id]), timeout=0.1)

    def _boxes_process_new(self, img, boxes, cam_id: str, spreader_20_tag = True):
        """
        处理箱角线和锁孔检测的新方法, spreader_20_tag 似乎没有用到？
        """
        target_corner = self.cam2pos[cam_id]
        corner_result = find_land_corner(img, boxes, target_corner, spreader_20_tag)

        # 获取的箱角和锁孔结果不为nonge时，保持以前的逻辑处理不变
        if corner_result is not None:
            cls_corner, rectangle, line_corner, lock_corner = corner_result
            if lock_corner is not None:
                # self.lstm_input['corner'][self.cam2pos[cam_id]].append(corner_pos)
                self.res_match[cam_id]['lock'] = tuple([lock_corner[0], lock_corner[1]])
            else:
                self.res_match[cam_id]['lock'] = tuple([])

            if line_corner is not None:
                # self.lstm_input['line'][self.cam2pos[cam_id]].append(line_corner)
                self.res_match[cam_id]['line'] = tuple([line_corner[0], line_corner[1]])
            else:
                self.res_match[cam_id]['line'] = tuple([])

            self.res_match[cam_id]["up_corner"] = tuple([])
            self.res_match[cam_id]["down_corner"] = tuple([])

            # 测试存图预览，不正式应用
            # if self.ALGL_CONFIG.DEBUG:
            #     self._debug_corner_save(cam_id, img, line_corner, rectangle)
                    
        else:
            # print(f"cam_id {cam_id} find_land_corner return None")
            pass

        if self.output_queue.qsize() > 2:
            self.output_queue.get(timeout=0.1)
        self.output_queue.put((cam_id, self.res_match[cam_id]), timeout=0.1)


    def _kpts_process_crop(self, points, cam_id: str, crop_x1, crop_y1):
        # TODO 一些结果筛选
        if len(points) > 0:
            self.res_match[cam_id]["up_corner"] = tuple([int(points[0][0])+crop_x1, int(points[0][1])+crop_y1])
        else:
            self.res_match[cam_id]["up_corner"] = tuple([])

        self.res_match[cam_id]["down_corner"] = tuple([]) 
        if len(points) > 3: # 置信度高的才认为是下层集装箱角点
            if points[3][2] > 0.75:
                self.res_match[cam_id]["down_corner"] = tuple([int(points[3][0])+crop_x1, int(points[3][1])+crop_y1])   

        self.res_match[cam_id]['line'] = tuple([])
        self.res_match[cam_id]['lock'] = self.res_match[cam_id]["down_corner"]
        if self.output_queue.qsize() > 2:
            self.output_queue.get(timeout=0.1)
        self.output_queue.put((cam_id, self.res_match[cam_id]), timeout=0.1)

    def _debug_img_save(self, ):
        save_dir = f'./debug_img_save/stack_land/'
        os.makedirs(save_dir, exist_ok=True)
        res_match = {
            "15": self.LD_res,
            "16": self.RD_res,
            "17": self.RU_res,
            "18": self.LU_res,
        }   
        merge_match = {
            "15": [0, 1120, 680, 1360],
            "16": [1120, 2240, 680, 1360],
            "17": [1120, 2240, 0, 680],
            "18": [0, 1120, 0, 680],
        }     

        for item in res_match.keys():
            if res_match[item]['res_img'] is not None:
                img_pth = os.path.join(save_dir, f"{item}_res.jpg") 
                cv2.imwrite(img_pth, res_match[item]['res_img'][200:-200, 400:-400])
 
            if res_match[item]['img'] is not None:
                temp_img = copy.deepcopy(res_match[item]['img'])
                if len(res_match[item]['up_corner']) > 0:
                    cv2.circle(temp_img, (res_match[item]['up_corner'][0], res_match[item]['up_corner'][1]), 
                        radius=5, color=(255, 0, 0), thickness=-1)
                if len(res_match[item]['down_corner']) > 0:
                    cv2.circle(temp_img, (res_match[item]['down_corner'][0], res_match[item]['down_corner'][1]), 
                        radius=5, color=(0, 255, 0), thickness=-1)
                if len(res_match[item]['lock']) > 0:
                    cv2.circle(temp_img, (res_match[item]['lock'][0], res_match[item]['lock'][1]), 
                        radius=5, color=(0, 0, 255), thickness=-1)
                if len(res_match[item]['line']) > 0:
                    cv2.circle(temp_img, (res_match[item]['line'][0], res_match[item]['line'][1]), 
                        radius=5, color=(0, 255, 128), thickness=-1)
                
                # TODO 图片拼接后保存
                img_pth = os.path.join(save_dir, f"{item}_debug.jpg")   
                cv2.imwrite(img_pth, temp_img[200:-200, 400:-400])

    def _debug_corner_save(self, cam_id, img, corner, rectangle):
        save_dir = f'./debug_img_save/stack_land/cls_corner/'
        os.makedirs(save_dir, exist_ok=True)
        cv2.circle(img, (corner[0], corner[1]), 10, (0, 255, 0), -1)

        points = np.array(rectangle, dtype=np.int32).reshape(-1, 2)
        cv2.rectangle(img, points[0], points[1], color=(255, 0, 0), thickness=3)
        img_pth = os.path.join(save_dir, f"{cam_id}_{time.time()}.jpg")   
        cv2.imwrite(img_pth, img)

class StackLandDetectNode(AlgorithmServiceNodeWithExceptionReporter[AlglStackLandDetectConfig]):
    def __init__(self, img_queue_list: list[Queue], res_queue_list: list[Queue], laser_input_queue, laser_output_queue, auto_register_devices=False):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(7))
        
        qos_profile_sensor_data.depth=1
        self.stack_land_detect_publisher: Publisher = self.create_publisher(
            msg_type=StackLandDetMsg,
            topic="/algl/StackLandDetMsg",
            qos_profile=qos_profile_sensor_data
        )

        self.timer = self.create_timer(
            timer_period_sec=0.04,
            callback=self._timer_callback
        )

        self.img_queue_list = img_queue_list
        self.res_queue_list = res_queue_list

        self.laser_input_queue = laser_input_queue
        self.laser_output_queue = laser_output_queue
        
        self.image_process = ImageProcess()

        self.laser_info = -1
        self.plc_info = None
        self.pre_spreader_landed = None 
        self.res_dict = {"15":None, 
                         "16":None, 
                         "17":None, 
                         "18":None}
        self.img_cnt = {15:0, 16:0, 17:0, 18:0} # 
        self.img_dict = {15:None, 16:None, 17:0, 18:None} # 
        self.land_save, self.save_cnt = False, 0 # 着箱保存的计数器

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            if frame is None:
                return 
            if self.plc_info is None:
                self.logger.warning(f"plc info is none")
                return 
            img = self.image_process.rectify_frame(frame.frame, str(camera_id))
            task = "bbox" # kpts
            if self.plc_info.spreader_lock == True and self.plc_info.hoist_height>4.8:
                task = "kpts"
            if self.plc_info.trolley_pos>1.5 and self.plc_info.hoist_height>4.8 and self.plc_info.spreader_landed:
                task = "kpts" # 堆场侧叠箱着箱

            map_cam = {15:0, 16:1, 17:2, 18:3}
            queue_id = map_cam[camera_id]
            if self.img_queue_list[queue_id].full():
                 self.img_queue_list[queue_id].get(timeout=0.1)
            self.img_queue_list[queue_id].put((img, str(camera_id), task), timeout=0.1)
            
            # print("put data", camera_id, self.img_queue_list[queue_id].qsize(), task, time.time(), )
            # self.img_cnt[camera_id] += 1

            self.img_dict[camera_id] = img
        except Empty: # qsize为判断后get报错
            self.img_queue_list[queue_id].put((img, str(camera_id), task), timeout=0.1)
        except Full:
            if self.img_queue_list[queue_id].full():
                 self.img_queue_list[queue_id].get(timeout=0.1)
            self.img_queue_list[queue_id].put((img, str(camera_id), task), timeout=0.1)            
        except Exception as e:
            self.logger.error(f"Failed to process camera{camera_id} message: {traceback.format_exc()}")
    
    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        # print("imu callback", id, type(msg))
        raise NotImplementedError
    
    def _lidar_callback(self, msg: PointCloud2, id: int):
        raise NotImplementedError

    def _plc_callback(self, msg: PlcMsg):
        '''
            img_gantry_deviation/gantry_angle
        '''
        self.plc_info = plc_utils.ros_to_zmq(msg)
        
        if self.plc_info.spreader_landed:
            self._process_laser_info() # 着箱时使用单点激光判断是否放偏
        else:
            self.laser_info = -1 # 未检测
        
        # 发生着箱动作时保存检测图片
        if self.pre_spreader_landed == False and self.plc_info.spreader_landed == True:
            self.land_save, self.save_cnt = True, 0
        if self.land_save and self.plc_info.spreader_landed:
            self.save_cnt += 1
        else: # 无着箱信号后的
            self.land_save = False
        if self.save_cnt > 1: # 保持3次再做保存
            self.logger.info("capture land signal, laser_info: {}".format(self.laser_info))
            self.logger.info("laser_details: {}".format([self.plc_info.laser1_height, self.plc_info.laser2_height,
                            self.plc_info.laser3_height, self.plc_info.laser4_height, self.plc_info.laser5_height,
                            self.plc_info.laser6_height, self.plc_info.laser7_height, self.plc_info.laser8_height]))
            self.logger.info("lock corner list, LD-{}, LU-{}, RD-{}, RU-{}".format(self.res_dict["15"]['lock'], self.res_dict["18"]['lock'],
                                                                                  self.res_dict["16"]['lock'], self.res_dict["17"]['lock'] ))
            self.logger.info("lock corner list, LD-{}, LU-{}, RD-{}, RU-{}".format(self.res_dict["15"]['line'], self.res_dict["18"]['line'],
                                                                                  self.res_dict["16"]['line'], self.res_dict["17"]['line'] ))
            self._land_result_vis()
            self.land_save, self.save_cnt = False, 0 
        self.pre_spreader_landed = copy.deepcopy(self.plc_info.spreader_landed)
        
    def _sync_callback(self, *msgs):
        pass
    
    def _rtk_callback(self, msg: RtkMsg):
        raise NotImplementedError
    
    def _laser_callback(self, msg: PointCloud, id: int):
        try:
            # 没有plc信息或未着箱时不处理2d激光点云
            if self.plc_info is None:
                return
            
            # FIXME 激光点云处理条件：
            # 1. 堆场侧：小车位置>3m（第一栋中心，小车位置3.45m）
            # 2. 非首层箱：吊具高度>3m（20尺2.6m，40尺2.9m）
            # 3. 吊具带箱：吊具闭锁状态
            # 4. 吊具处于着箱状态
            if self.plc_info.trolley_pos < 3 or self.plc_info.hoist_height < 3:
                return
            
            if self.plc_info.spreader_lock and self.plc_info.spreader_landed:
                np_array = np.asarray([[p.x, p.y, p.z] for p in msg.points], dtype=np.float32)
                det_data = {
                    "device_id": id,
                    "points": np_array,
                }

                if self.laser_input_queue.full():
                    self.laser_input_queue.get(timeout=0.002)
                self.laser_input_queue.put(det_data, timeout=0.002)
        except Empty:
            pass
        except Full:
            pass
        except Exception as e:
            self.logger.error(f"Failed to process laser{id} message: {traceback.format_exc()}")
     
    def _process_laser_info(self, ):  
        #  laser_info # 0 -- NG ; 1 -- OK ; -1 -- 不检测
        # 如果放箱了 ， 就一直触发 ； 不放箱不触发
        if (self.plc_info is None) or (not self.plc_info.spreader_landed) :
            self.laser_info = -1
            return
        # 
        now_info = [self.plc_info.laser1_height,self.plc_info.laser2_height,self.plc_info.laser3_height,
                    self.plc_info.laser4_height,self.plc_info.laser5_height,self.plc_info.laser6_height,
                    self.plc_info.laser7_height,self.plc_info.laser8_height]
        # notice ！！！ 强制逻辑
        now_info = [self.plc_info.laser1_height,self.plc_info.laser2_height,self.plc_info.laser3_height,
                    3600,3600,self.plc_info.laser6_height,
                    self.plc_info.laser7_height,self.plc_info.laser8_height]
    
        # TODO 雷达故障时的逻辑判断
        if self.plc_info.spreader_lock == True:
            height_threshold = 3500 # 单位 mm ， 高度小于3500mm 时，下方有箱子
        elif self.plc_info.spreader_unlock == True:
            height_threshold = 1000
        else:
            height_threshold = 3500
        ng_count = 0
        ng_index = []
        self.laser_info = 0

        for i in range(len(now_info)):
            # 高度小于 height_threshold 时 NG
            if now_info[i] - height_threshold < 0 :
                ng_count += 1
                ng_index.append(i+1)
            
        if ng_count >= 3 :
            # 大于等于3个点  放箱失败
            self.laser_info = 0
            return
        
        if ng_count <= 1 : 
            # 只有一个点的时候 ， 判断为 放箱成功
            self.laser_info = 1
            return

        # NG点 = 2 个 ， 只要不是同侧的两个角 ， 都判断为ng
        if 1 in ng_index and 2 not in ng_index:
            self.laser_info = 0
            return
        
        if 2 in ng_index and 1 not in ng_index:
            self.laser_info = 0
            return
        
        if 8 in ng_index and 7 not in ng_index:
            self.laser_info = 0
            return
        
        if 7 in ng_index and 8 not in ng_index:
            self.laser_info = 0
            return
        
        if 6 in ng_index and 5 not in ng_index:
            self.laser_info = 0
            return
        
        if 5 in ng_index and 6 not in ng_index:
            self.laser_info = 0
            return
        
        if 3 in ng_index and 4 not in ng_index:
            self.laser_info = 0
            return
        
        if 4 in ng_index and 3 not in ng_index:
            self.laser_info = 0
            return

        # 同侧两个角NG ； 判断为 OK
        self.laser_info = 1

    def _timer_callback(self):
        for i in range(4):
            if self.res_queue_list[i].qsize() == 0:
                continue
            (cam_id, res_dict) = self.res_queue_list[i].get(timeout=0.1)
            self.res_dict[cam_id] = res_dict
        #     print("get res", cam_id, time.time(), self.res_queue_list[i].qsize())
        # print(self.img_cnt)
        
        if self.res_dict["15"] is None \
            or self.res_dict["16"] is None\
            or self.res_dict["17"] is None\
            or self.res_dict["18"] is None:
            return # 未更新识别结果时
        
        # TODO 
        msg = StackLandDetMsg()
        msg.corner_ld = self.res_dict["15"]['lock']
        msg.corner_lu = self.res_dict["18"]['lock']
        msg.corner_rd = self.res_dict["16"]['lock']
        msg.corner_ru = self.res_dict["17"]['lock']
        
        if (len(self.res_dict["15"]['lock']) > 0) or (len(self.res_dict["16"]['lock']) > 0) \
            or (len(self.res_dict["18"]['lock']) > 0) or (len(self.res_dict["17"]['lock']) > 0):
            msg.has_corner = True

        msg.line_ld = self.res_dict["15"]['line']
        msg.line_lu = self.res_dict["18"]['line']
        msg.line_rd = self.res_dict["16"]['line']
        msg.line_ru = self.res_dict["17"]['line']
        
        if (len(self.res_dict["15"]['line']) > 0) or (len(self.res_dict["16"]['line']) > 0) \
            or (len(self.res_dict["18"]['line']) > 0) or (len(self.res_dict["17"]['line']) > 0):
            msg.has_line = True

        msg.laser_info = self.laser_info

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"stack_land_detect_frame"
        msg.header = msg_header

        self.stack_land_detect_publisher.publish(msg)

    def _land_result_vis(self):
        try:
            if self.plc_info.spreader_lock:
                task_type = "land"
            elif self.plc_info.spreader_unlock:
                task_type = "pick"
            else:
                task_type = "unknow"            
            save_dir = f'./debug_img_save/stack_land/{datetime.now().strftime("%Y_%m_%d_%H_%M_%S.%f")[:-3]}_{task_type}'
            os.makedirs(save_dir, exist_ok=True)
            merge_match = {
                15: [0, 1120, 680, 1360],
                16: [1120, 2240, 680, 1360],
                17: [1120, 2240, 0, 680],
                18: [0, 1120, 0, 680],
            }     
            merge_w, merge_h = 2240, 1360 # 原图1920*1080， 400/200
            img_merge = np.zeros((merge_h, merge_w, 3), dtype=np.uint8)
            for item in self.img_dict.keys():
                if self.img_dict[item] is not None:
                    temp_img = copy.deepcopy(self.img_dict[item])
                    img_pth = os.path.join(save_dir, f"{item}.jpg") 
                    cv2.imwrite(img_pth, temp_img)
                    cam_id_str = str(item)
                    if len(self.res_dict[cam_id_str]['up_corner']) > 0:
                        cv2.circle(temp_img, (self.res_dict[cam_id_str]['up_corner'][0], self.res_dict[cam_id_str]['up_corner'][1]), 
                            radius=5, color=(255, 0, 0), thickness=-1)
                    if len(self.res_dict[cam_id_str]['down_corner']) > 0:
                        cv2.circle(temp_img, (self.res_dict[cam_id_str]['down_corner'][0], self.res_dict[cam_id_str]['down_corner'][1]), 
                            radius=5, color=(0, 255, 0), thickness=-1)
                    if len(self.res_dict[cam_id_str]['lock']) > 0:
                        cv2.circle(temp_img, (self.res_dict[cam_id_str]['lock'][0], self.res_dict[cam_id_str]['lock'][1]), 
                            radius=5, color=(0, 0, 255), thickness=-1)
                    if len(self.res_dict[cam_id_str]['line']) > 0:
                        cv2.circle(temp_img, (self.res_dict[cam_id_str]['line'][0], self.res_dict[cam_id_str]['line'][1]), 
                            radius=5, color=(0, 255, 128), thickness=-1)
                    img_merge[merge_match[item][2]:merge_match[item][3], 
                        merge_match[item][0]:merge_match[item][1]]  = temp_img[200:-200, 400:-400]
            
            img_pth = os.path.join(save_dir, f"img_merge.jpg")
            cv2.imwrite(img_pth, img_merge)
        except:
            self.logger.warning("save land res failed, {}".format(traceback.format_exc()))


def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("algl_stack_land_detect_node")

    img_queue_list = [Queue(maxsize=4) for _ in range(4)]
    res_queue_list = [Queue(maxsize=4) for _ in range(4)]

    laser_input_queue: Queue = Queue(maxsize=6)
    laser_output_queue: Queue = Queue(maxsize=1)


    stack_land_detect_node = StackLandDetectNode(img_queue_list, res_queue_list, laser_input_queue, laser_output_queue)

    workers = [StackLandImageProcess(img_queue_list[i], res_queue_list[i], i, stack_land_detect_node.ALGL_CONFIG) for i in range(4)]
    for w in workers:
        w.start()

    # 启动激光点云处理线程
    laser_worker = LaserDetectWorker(
        laser_input_queue=laser_input_queue,
        laser_output_queue=laser_output_queue,
        device_ids=[40, 41, 42, 43, 44, 45],
    )
    laser_worker.start()
    
    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(stack_land_detect_node, freq=0.04, spin_interval=0)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"stack_land_detect_node启动失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 确保节点销毁时上报异常
        try:
            stack_land_detect_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")
        
        if rclpy.ok():
            rclpy.shutdown()

        for q in img_queue_list + res_queue_list:
            try:
                q.close()       
                q.cancel_join_thread()  
            except Exception:
                pass

        for w in workers:
            if w.is_alive():
                w.close()
                w.kill()      