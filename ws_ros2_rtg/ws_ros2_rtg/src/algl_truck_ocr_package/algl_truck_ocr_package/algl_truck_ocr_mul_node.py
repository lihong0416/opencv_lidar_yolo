import copy
import traceback
import numpy as np
from algorithms_package.configs.algl_config_base import AlglTruckOcrConfig
from rtg_common_package import plc_utils
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from algorithms_package.configs import config_det_cntr_cls, config_det_cntr

from typing import Optional
import cv2
import os
import rclpy
from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg import CameraMsg
from rtg_algorithm_interfaces.msg import (TruckOcrMsg, ImageData, RecognizeResult, 
                                          GuidTask, GuidRes, TruckDetectMsg)

from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
from std_msgs.msg import Header
import time
from rtg_common_package.base.camera_base import FrameStruct
from rclpy.qos import qos_profile_sensor_data
from algorithms_package.algl_utils.ImageProcess import ImageProcess
from multiprocessing import Queue, Process
from queue import Empty, Full
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

class TruckOcrImageProcess(Process):
    def __init__(self, input_queue:Queue, output_queue:Queue, worker_id:int, ALGL_CONFIG: AlglTruckOcrConfig):
        super().__init__(daemon=True)
        self.ALGL_CONFIG: AlglTruckOcrConfig = ALGL_CONFIG
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.worker_id = worker_id      

        self.container_code_res = {
            'state': 0,
            'confident': 0.0,
            'result': '',
            'images':{
                'image': '',
                'datetime': 0
            }
        }
        self.old_container_code_res = {
            'state': 0,
            'confident': 0.0,
            'result': '',
            'images':{
                'image': '',
                'datetime': 0
            }
        }
        self.container_iso_res = {
            'state': 0,
            'confident': 0.0,
            'result': '',
            'images':{
                'image': '',
                'datetime': 0
            }
        }
        self.old_container_iso_res = {
            'state': 0,
            'confident': 0.0,
            'result': '',
            'images':{
                'image': '',
                'datetime': 0
            }
        }
        self.container_type = {
            'state': 0,
            'confident': 0.0,
            'result': '',
            'images':{
                'image': '',
                'datetime': 0
            }
        }
        self.old_container_type = {
            'state': 0,
            'confident': 0.0,
            'result': '',
            'images':{
                'image': '',
                'datetime': 0
            }
        }

        self.rec_res = {
            'container_fr':'',
            'container_code':self.container_code_res,
            'container_iso':self.container_iso_res,
            'container_type':self.container_type
        }

        self.old_rec_res = {
            'container_fr':'',
            'container_code':self.old_container_code_res,
            'container_iso':self.old_container_iso_res,
            'container_type':self.old_container_type
        }

        self.car_rec_count = 0

        self.image_process = ImageProcess()

        self.plc_info: Optional[PlcRtgStatus] = None   
                    
    def compare_rec_res(self, key):
        old_res = self.old_rec_res[key]['result']
        now_res = self.rec_res[key]['result']
        old_conf = self.old_rec_res[key]['confident']
        now_conf = self.rec_res[key]['confident']
        
        # 筛选识别结果
        if old_res != now_res:
            if (now_conf >= old_conf or now_conf > 0.99):
                self.old_rec_res[key] = self.rec_res[key]
                return True
            else:
                self.rec_res[key] = self.old_rec_res[key]
                return False
        else:
            return False # 
            if now_conf >= old_conf:
                self.old_rec_res[key] = self.rec_res[key]
                return True
            else:
                return False

    # 集装箱分类
    def _cntr_cls(self, img, camera_id, container_x, container_fr):
        obj_lst = self.cntr_cls_detector.infer([img])[0]
        # 0=普通箱      1=冷藏箱  4=开顶箱     3=罐箱  5=框架箱   2=危险品箱  6=散货箱 99=其他
        # DC普通集装箱, RC冷藏箱, OT开顶集装箱, TK罐箱, FR框架箱, FC平板集装箱
        if len(obj_lst) > 0:
            self.rec_res['container_type']['state'] = 1
            for class_id, class_name, score, p1p2, oxywh in obj_lst:
                if self.ALGL_CONFIG.DEBUG:
                    self.debug_img_save(obj_lst, img, '38', 'cntr_cls')
                
                self.rec_res['container_type']['confident'] = score
                if class_name == 'DC':
                    self.rec_res['container_type']['result'] = '0'
                elif class_name == 'RC':
                    self.rec_res['container_type']['result'] = '1'
                elif class_name == 'OT':
                    self.rec_res['container_type']['result'] = '4'
                elif class_name == 'TK':
                    self.rec_res['container_type']['result'] = '3'
                elif class_name == 'FR':
                    self.rec_res['container_type']['result'] = '5'
                elif class_name == 'FC':
                    self.rec_res['container_type']['result'] = '99'
                # TODO 临时强制
                self.rec_res['container_type']['result'] = '0'
        else:
            self.rec_res['container_type'] = {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images':{
                    'image': '',
                    'datetime': int(time.time() * 1000)
                }
            }
        
        if container_x == 0.0:
            self.rec_res['container_type'] = {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images':{
                    'image': '',
                    'datetime': int(time.time() * 1000)
                }
            }
            self.old_rec_res['container_type'] = {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images':{
                    'image': '',
                    'datetime': 0
                }
            }

        if self.compare_rec_res('container_type'):
            image_p, time_stamp = self.image_process._save_yolo_img(obj_lst, img, 'truck_ocr', '38')
            self.rec_res['container_type']['images'] = {
                'image': image_p,
                'datetime': time_stamp
            }
        else:
            self.rec_res['container_type']['images'] = {
                'image': self.old_rec_res['container_type']['images']['image'],
                'datetime': int(time.time() * 1000)
            }

        if self.output_queue.full():
            self.output_queue.get(timeout=0.1)
        self.output_queue.put(('38', self.rec_res['container_type'], 'container_type'), timeout=0.1)
        
    # 箱号识别
    def _cntr_num(self, img, camera_id, container_x, container_fr):
        self.rec_res['container_fr'] = container_fr
        if self.output_queue.full():
            self.output_queue.get(timeout=0.1)
        self.output_queue.put((camera_id, self.rec_res['container_fr'], 'container_fr'), timeout=0.1)
        result_dict = self.cntr_ocr_rec.process_imgs([img])
        if result_dict['cntr_num']['rec_str'] is not None and result_dict['cntr_num']['rec_str'] != "":
            if self.ALGL_CONFIG.DEBUG:
                self.debug_img_save(result_dict, img, camera_id, 'cntr_num')
            
            self.rec_res['container_code'] = {
                'state': 1,
                'confident': result_dict['cntr_num']['rec_score'][0] if isinstance(result_dict['cntr_num']['det_box'], list) \
                            else result_dict['cntr_num']['rec_score'],
                'result': result_dict['cntr_num']['rec_str'],
                'images': {
                    'image': '', 
                    'datetime': 0
                }
            }
            
            if self.compare_rec_res('container_code'):
                image_p, time_stamp = self.image_process._save_ocr_img(img, result_dict, "truck_ocr_node", camera_id)
                self.rec_res['container_code']['images'] = {
                    'image': image_p,
                    'datetime': time_stamp
                }
            else:
                self.rec_res['container_code']['images'] = {
                    'image': self.old_rec_res['container_code']['images']['image'],
                    'datetime': int(time.time() * 1000)
                }
                
            if self.output_queue.full():
                self.output_queue.get(timeout=0.1)
            self.output_queue.put((camera_id, self.rec_res['container_code'], 'container_code'), timeout=0.1)
        else:
            self.rec_res['container_code'] = {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images': {
                    'image': '',
                    'datetime': int(time.time() * 1000)
                }
            }
            # TODO 逐字符
        
        if result_dict['iso']['rec_str'] is not None or result_dict['iso']['rec_str'] != "":
            if self.ALGL_CONFIG.DEBUG:
                self.debug_img_save(result_dict, img, camera_id, 'cntr_num')
            
            self.rec_res['container_iso'] = {
                'state': 1,
                'confident': result_dict['iso']['rec_score'],
                'result': result_dict['iso']['rec_str'],
                'images': {
                    'image': '',
                    'datetime': int(time.time() * 1000)
                }
            }
            if self.compare_rec_res('container_iso'):
                image_p, time_stamp = self.image_process._save_ocr_img(img, result_dict, "truck_ocr", '24')
                self.rec_res['container_iso']['images'] = {
                    'image': image_p,
                    'datetime': time_stamp
                }
            else:
                self.rec_res['container_iso']['images'] = {
                    'image': self.old_rec_res['container_iso']['images']['image'],
                    'datetime': int(time.time() * 1000)
                }
            if self.output_queue.full():
                self.output_queue.get(timeout=0.1)
            self.output_queue.put((camera_id, self.rec_res['container_iso'], 'container_iso'), timeout=0.1)
        
        else:
            self.rec_res['container_iso'] = {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images': {
                    'image': '',
                    'datetime': int(time.time() * 1000)
                }
            }

    
    def run(self, ):
        if self.worker_id == 0:
            from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
            self.cntr_cls_detector = YOLOv5Detector.from_config(config_det_cntr_cls) # 集装箱分类模型
        elif self.worker_id in [1, 2]:
            from algorithms_package.algorithms.ppocr.paddlev5_cntr_ocr import OCR_Process as Cntr_OCR_Process
            det_model_dir = "/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/weights/cntr_det_infer_PP-OCRv5_server"
            rec_model_dir = "/home/dnt/ws_ros2_rtg/src/algorithms_package/algorithms_package/weights/cntr_rec_infer_PP-OCRv5_server"
            self.cntr_ocr_rec = Cntr_OCR_Process(det_model_dir, rec_model_dir) # 箱号识别模型
        else:
            print(f"== erro workid {self.worker_id} ==")

        print("init start")
        while True:
            try:
                tik = time.time()
                if self.input_queue.empty():
                    time.sleep(0.05)
                    # print(self.worker_id, "len == 0")
                    continue
                (img, camera_id, task, container_x, container_fr) = self.input_queue.get(timeout=0.1)
                print(self.worker_id, task, "get image cost time=", time.time()-tik)
                tik = time.time()
                
                if task == 'cntr_cls':
                    self._cntr_cls(img, camera_id, container_x, container_fr)

                elif task == 'cntr_num':
                    self._cntr_num(img, camera_id, container_x, container_fr)

                print(self.worker_id, task, "calculate cost time=", time.time()-tik)

                
            except Empty: # 取图队列为空，等待传图后继续
                # print(self.worker_id, "Empty img queue")
                time.sleep(0.1)
 
            except Full: # 结果队列满，需要主动取出
                if self.output_queue.qsize() > 2:
                        self.output_queue.get(timeout=0.1)
                    # 一个要更新把所有都传进去 or 只更新需要更新的，
                self.output_queue.put((camera_id, self.rec_res), timeout=0.1)                
            except:
                traceback.print_exc()
            finally:
                time.sleep(0.001)


    def draw_ocr_4point(self, det_boxes, rec_scores, rec_str, img, cam):
        if isinstance(rec_scores, list):
            for idx, (box, score) in enumerate(zip(det_boxes, rec_scores)):
                if box is not None and len(box) == 4:
                    pts = box.reshape((-1, 1, 2)).astype(int)
                    debug_img = cv2.polylines(img, [pts], isClosed=True, color=(128, 128, 0), thickness=2)
                    # 绘制 OCR 字符串和置信度
                    cv2.putText(debug_img, f"{rec_str} : {str(score)[:4]}", 
                                tuple(box[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (128, 128, 0), 2)
                    save_dir = './debug_img_save/truck_ocr'
                    os.makedirs(save_dir, exist_ok=True)
                    cv2.imwrite(os.path.join(save_dir, f'{cam}_side_ocr_{idx}.jpg'), debug_img)
        else:
            box = np.array(det_boxes)
            if box is not None and len(box) == 4:
                score = rec_scores
                pts = box.reshape((-1, 1, 2)).astype(int)
                debug_img = cv2.polylines(img, [pts], isClosed=True, color=(128, 128, 0), thickness=2)
                cv2.putText(debug_img, f"{rec_str} : {str(score)[:4]}", 
                            tuple(box[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (128, 128, 0), 2)
                save_dir = './debug_img_save/truck_ocr'
                os.makedirs(save_dir, exist_ok=True)
                cv2.imwrite(os.path.join(save_dir, f'{cam}_side_ocr.jpg'), debug_img)


    def debug_img_save(self, res, img, cam, task):
        if task == 'cntr_cls':
            for class_id, class_name, score, p1p2, oxywh in res:
                debug_img = copy.deepcopy(img)
                debug_img = cv2.rectangle(debug_img, 
                                (p1p2[0], p1p2[1]), 
                                (p1p2[2], p1p2[3]), 
                                (128, 128, 0), 5)
                debug_img = cv2.putText(debug_img, str(class_name) \
                                        +":"+str(score)[:4], 
                                        (p1p2[2], p1p2[3]), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (128, 128, 0), 2)
                save_dir = './debug_img_save/cntr_cls'
                os.makedirs(save_dir, exist_ok=True)
                cv2.imwrite(os.path.join(save_dir, f'{cam}_cntr_cls.jpg'), debug_img)

        elif task == 'cntr_num':
            cntr_det_boxes = res['cntr_num']['det_box']
            cntr_rec_str = res['cntr_num']['rec_str']
            cntr_rec_scores = res['cntr_num']['rec_score']
            iso_det_boxes = res['iso']['det_box']
            iso_rec_str = res['iso']['rec_str']
            iso_rec_scores = res['iso']['rec_score']
            debug_img = copy.deepcopy(img)
            self.draw_ocr_4point(cntr_det_boxes, cntr_rec_scores, cntr_rec_str, debug_img, cam)
            self.draw_ocr_4point(iso_det_boxes, iso_rec_scores, iso_rec_str, debug_img, cam)

class TruckOcrNode(AlgorithmServiceNodeWithExceptionReporter[AlglTruckOcrConfig]):  
    def __init__(self, img_queue_list: list[Queue], res_queue_list: list[Queue]):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(10))

        qos_profile_sensor_data.depth=1
        self.truck_ocr_publisher: Publisher = self.create_publisher(
            msg_type=TruckOcrMsg,
            topic="/algl/TruckOcrMsg",
            qos_profile=qos_profile_sensor_data
        )

        self.img_queue_list = img_queue_list
        self.res_queue_list = res_queue_list

        # 集卡引导任务和结果接收
        self._init_guid_task_subscriber()
        self._init_guid_res_subscriber()
        self._init_truck_detect_subscriber()
        self.image_process = ImageProcess()
        self.MC301: Optional[GuidTask] = None
        # 强制测试任务
        self.MC301 = GuidTask(
            in_guid=True, # 引导状态
            lane_id='00', # 车道号 
            pick_or_drop=2, # 抓放箱 1-pick 2-drop
            truck_id='JV1', # 
            ignore_truck=False,
            cntr_size=20,
            truck_pos='front', # front
            truck_type='ITK'
        )
        
        self.guid_state = 0 # 引导状态，0=未引导 1=引导中 2=引导到位 3=故障
        self.truck_distance = 0.0

        self.has_truck = False
        self.truck_direction = "none"
        self.truck_load_state = ""
        self.container_pos = []
        self.plc_info = None

        self.timer = self.create_timer(
            timer_period_sec=0.1,
            callback=self._timer_callback
        )

        self.rec_res = {
            'container_fr':'',
            'container_code': {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images':{
                    'image': '',
                    'datetime': 0
                },
            },
            'container_iso': {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images':{
                    'image': '',
                    'datetime': 0
                },
            },
            'container_type': {
                'state': 0,
                'confident': 0.0,
                'result': '',
                'images':{
                    'image': '',
                    'datetime': 0
                },
            }
        }

    def refresh_rec_res(self, key):
        self.rec_res[key] = {
            'state': 0,
            'confident': 0.0,
            'result': '',
            'images':{
                'image': '',
                'datetime': 0
            }
        }

    def _init_guid_task_subscriber(self):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.guid_task_subscriber = self.create_subscription(
            msg_type=GuidTask, 
            topic="/algl/GuidTask", 
            callback=self._guid_task_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )
    
    def _init_guid_res_subscriber(self):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.guid_res_subscriber = self.create_subscription(
            msg_type=GuidRes, 
            topic="/algl/GuidRes", 
            callback=self._guid_res_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

    def _init_truck_detect_subscriber(self, ):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.truck_detect_subscriber = self.create_subscription(
            msg_type=TruckDetectMsg, 
            topic="/algl/TruckDetectMsg", 
            callback=self._truck_detect_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

    def _guid_task_callback(self, msg:GuidTask):
        self.MC301 = msg

    def _guid_res_callback(self, msg:GuidRes): 
        self.guid_state = msg.guid_state
        self.truck_distance = msg.truck_distance

    def _truck_detect_callback(self, msg: TruckDetectMsg):
        self.has_truck = msg.has_truck
        self.truck_direction = msg.truck_direction.result
        self.truck_load_state = msg.truck_load_state.result
        self.container_pos = list(msg.container_pos)
        # print(type(self.container_pos), self.container_pos)

    def put_queue(self, queue_id, img, camera_id, task, container_x, container_fr):
        self.logger.debug(f"{queue_id}, img, {camera_id}, {task}, {container_x}, {container_fr}")
        try:
            if self.img_queue_list[queue_id].full():
                self.img_queue_list[queue_id].get(timeout=0.1)
            self.img_queue_list[queue_id].put((img, str(camera_id), task, container_x, container_fr), timeout=0.1)
        except Empty: # 队列为空则放入
            # print(queue_id, camera_id, task, self.img_queue_list[queue_id].qsize())
            self.img_queue_list[queue_id].put((img, str(camera_id), task, container_x, container_fr), timeout=0.05)
        except Full:  # 队列满则取出后再放
            self.img_queue_list[queue_id].get(timeout=0.1)
            self.img_queue_list[queue_id].put((img, str(camera_id), task, container_x, container_fr), timeout=0.05)
        except:
            pass
        
    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        # from algorithms_package.algorithms.yolov8.predictor.det_predictor import YOLOv8Det
        # self.cntr_detector = YOLOv8Det.from_config(config_det_cntr)
        map_cam = {
            'cntr_cls': 0, # 集卡分类任务
            '20_cntr_num': 1, # 20尺箱识别任务
            'huge_cntr_num': 2 # 40尺箱识别任务
        }
        
        try:
            if frame is None:
                return
            
            img = frame.frame

            if self.has_truck:     
                # region 特殊箱分类
                if camera_id == 38:
                    # if self.truck_load_state in ["100", "001", "010", "101", "111", "121"]: # 如果集卡带箱 100=前20尺 001=后20尺 010=中20尺 111=大箱40尺 121=大箱45尺 101=双箱
                    for cntr_pos in self.container_pos:
                        self.put_queue(map_cam['cntr_cls'], img, 38, 'cntr_cls', cntr_pos.container_x, cntr_pos.container_fr)
                # endregion
                
                # region 侧面箱号识别
                if camera_id in [23, 24]:
                    if self.truck_load_state in ["100", "001", "010", "101"]: # 如果集卡带箱 100=前20尺 001=后20尺 010=中20尺 111=大箱40尺 121=大箱45尺 101=双箱
                        if camera_id == 23:
                            for cntr_pos in self.container_pos:
                                if 1000 < cntr_pos.container_x <2800:
                                    self.logger.info("进箱 20 尺识别")
                                    # res = self.cntr_detector.infer([img])[0]
                                    # res_tensor = res.boxes.data
                                    # if res_tensor is None or res_tensor.numel() == 0:
                                    #     return
                                    # else:
                                    self.put_queue(map_cam['20_cntr_num'], img, 23, 'cntr_num', cntr_pos.container_x, cntr_pos.container_fr)
                    
                    elif self.truck_load_state in ["111", "121"]:
                        # print(camera_id, time.time(), self.has_truck, self.truck_load_state, type(self.truck_load_state), self.container_pos)
                        if camera_id == 24:
                            for cntr_pos in self.container_pos:
                                if 1400 < cntr_pos.container_x < 2400:
                                    self.logger.info("进箱 40/45 尺识别")
                                    # res = self.cntr_detector.infer([img])[0]
                                    # res_tensor = res.boxes.data
                                    # if res_tensor is None or res_tensor.numel() == 0:
                                    #     return
                                    # else:
                                    self.put_queue(map_cam['huge_cntr_num'], img, 24, 'cntr_num', cntr_pos.container_x, cntr_pos.container_fr)
                    
                    # print(self.plc_info is None)
                    if self.plc_info is not None:
                        # 吊具在车道侧且带箱
                        if  (self.plc_info.hoist_height < 7.0 and \
                            self.plc_info.trolley_pos  < 2.0 and \
                            self.plc_info.spreader_lock == True):
                            # 20尺吊具 - C12
                            if self.plc_info.spreader_20f == True and camera_id==23:
                                self.logger.info("出箱 20尺 识别触发")
                                # res = self.cntr_detector.infer([img])[0]
                                # res_tensor = res.boxes.data
                                # if res_tensor is None or res_tensor.numel() == 0:
                                #     return
                                # else:
                                for cntr_pos in self.container_pos:
                                    self.put_queue(map_cam['20_cntr_num'], img, 23, 'cntr_num', cntr_pos.container_x, cntr_pos.container_fr)
                            # 40/45尺吊具 - C13
                            if (self.plc_info.spreader_40f == True or self.plc_info.spreader_45f == True ) and camera_id==24:
                                self.logger.info("出箱 40/45尺 识别触发")
                                # res = self.cntr_detector.infer([img])[0]
                                # res_tensor = res.boxes.data
                                # if res_tensor is None or res_tensor.numel() == 0:
                                #     return
                                # else:
                                for cntr_pos in self.container_pos:
                                    self.put_queue(map_cam['huge_cntr_num'], img, 24, 'cntr_num', cntr_pos.container_x, cntr_pos.container_fr)
                # endregion

            else:
                items = ['container_code', 'container_iso', 'container_type']
                for item in items:
                    # 没车的时候刷新结果
                    self.refresh_rec_res(item)

        except Empty:
            self.logger.warning(f"{camera_id} queue empty")           
        except Full:
            self.logger.warning(f"{camera_id} queue full")    

        except Exception as e:
            self.logger.error(f"Failed to process camera{camera_id} message: {traceback.format_exc()}")

    def _camera_callback(self, msg: CameraMsg):
        pass

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        pass
    
    def _lidar_callback(self, msg: PointCloud2, id: int):
        pass
    
    def _plc_callback(self, msg: PlcMsg):
        '''
            img_gantry_deviation/gantry_angle
        '''
        self.plc_info = plc_utils.ros_to_zmq(msg)
        
    def _sync_callback(self, *msgs):
        pass
    
    def _rtk_callback(self, msg: RtkMsg):
        raise NotImplementedError
    
    def _laser_callback(self, msg):
        raise NotImplementedError

    def send_msg(self):
        msg = TruckOcrMsg()
        # print(self.rec_res)
        fields = [
            'container_code',
            'container_iso',
            'container_type',
        ]

        for field in fields:
            result = self._build_recognize_result(field)
            setattr(msg, field, result)
        msg.container_fr = self.rec_res['container_fr']
        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"truck_ocr_frame_{id}"
        msg.header = msg_header
        self.truck_ocr_publisher.publish(msg)

        # self.logger.info(msg)

    def _build_recognize_result(self, key: str) -> RecognizeResult:
        image_data = ImageData()
        image_data.image = self.rec_res[key]['images']['image']
        image_data.datetime = self.rec_res[key]['images']['datetime']
        result = RecognizeResult()
        result.item = key
        result.state = self.rec_res[key]['state']
        result.confident = self.rec_res[key]['confident']
        result.result = self.rec_res[key]['result']
        result.images = [image_data]
        return result

    def _timer_callback(self):
        try:
            # TODO 定时回调收取消息
            for i in range(3):
                # print(i, time.time(), self.res_queue_list[i].qsize())
                if self.res_queue_list[i].empty():
                    continue
                res_item = self.res_queue_list[i].get(timeout=0.1)
                cam_id, res, key = res_item
                self.rec_res[key] = res
            
            self.send_msg()

        except Empty:
            self.logger.warning("res empty".format(traceback.format_exc()))    
        except:
            self.logger.warning("{}".format(traceback.format_exc()))            


def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("algl_truck_ocr_node_node")
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    # os.environ['OMP_NUM_THREADS'] = '8'
    img_queue_list = [Queue(maxsize=4) for _ in range(3)]
    res_queue_list = [Queue(maxsize=4) for _ in range(3)]
    truck_ocr_node = TruckOcrNode(img_queue_list, res_queue_list) 
    workers = [TruckOcrImageProcess(img_queue_list[i], res_queue_list[i], i, truck_ocr_node.ALGL_CONFIG) for i in range(3)]
    for w in workers:
        w.start()
     

    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(truck_ocr_node, freq=0.1, spin_interval=0)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"truck_ocr_node启动失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        truck_ocr_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

        for q in img_queue_list + res_queue_list:
            try:
                q.close()
                q.cancel_join_thread()
            except:
                pass

        for w in workers:
            if w.is_alive():
                w.close()
            w.kill()      
                