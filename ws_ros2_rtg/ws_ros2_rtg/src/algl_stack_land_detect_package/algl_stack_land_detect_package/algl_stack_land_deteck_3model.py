from algorithms_package.configs.algl_config_base import AlglStackLandDetectConfig
from rtg_common_package import plc_utils
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from algorithms_package.algorithms.yolov8.predictor.kpt_predictor import YOLOv8Pose
from algorithms_package.algorithms.yolov8.predictor.det_predictor import YOLOv8Det
from algorithms_package.configs import config_kpt_cntr_corner , config_det_stackland_land_v8 , config_det_stackland_locks_v8
import rclpy
from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg import CameraMsg
from rtg_algorithm_interfaces.msg import StackLandDetMsg, ExecStatusMsg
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
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from algl_stack_land_detect_package.utils.pos_fitter import RectFitter

class StackLandImageProcess(Process):
    def __init__(self, input_queue: Queue, output_queue: Queue, worker_id: int, ALGL_CONFIG: AlglStackLandDetectConfig):
        super().__init__(daemon=True)
        self.ALGL_CONFIG: AlglStackLandDetectConfig = ALGL_CONFIG
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.worker_id = worker_id
        self.cam2pos = ALGL_CONFIG.CAM_2_POS
        self.init_res_dict()

    def init_res_dict(self, ):
        self.LU_res = {
            'img': None,
            "res_img": None,
            'up_corner': [],
            'down_corner': [],
            'lock': [],
            'line': [],
        }

        self.LD_res = {
            'img': None,
            "res_img": None,
            'up_corner': [],
            'down_corner': [],
            'lock': [],
            'line': [],
        }

        self.RU_res = {
            'img': None,
            "res_img": None,
            'up_corner': [],
            'down_corner': [],
            'lock': [],
            'line': [],
        }

        self.RD_res = {
            'img': None,
            "res_img": None,
            'up_corner': [],
            'down_corner': [],
            'lock': [],
            'line': [],
        }

        self.res_match = {
            "15": self.LD_res,
            "16": self.RD_res,
            "17": self.RU_res,
            "18": self.LU_res,
        }

    def run(self, ):
        # task == pick 抓箱（车道侧和堆场侧）
        # task == land 开底
        # task == kpts 堆叠箱

        self.pick_detector =  YOLOv8Det.from_config(config_det_stackland_locks_v8)
        self.land_detector =  YOLOv8Det.from_config(config_det_stackland_land_v8)
        self.corner_kpts_predictor = YOLOv8Pose.from_config(config_kpt_cntr_corner)
        # tik = time.time()

        while True:
            if self.input_queue.qsize() == 0:
                time.sleep(0.05)
                continue

            try:

                (img, cam_id, task) = self.input_queue.get(timeout=0.1)

                if task == "land":
                    res = self.land_detector.infer(img)[0]

                    boxes = res.boxes.data.cpu().numpy()
                    self._land_box_process(boxes, cam_id)

                    if self.ALGL_CONFIG.DEBUG:
                        self.res_match[cam_id]["res_img"] = res.plot(line_width=2, )
                        self.res_match[cam_id]['img'] = img

                elif task == "pick":
                    res = self.pick_detector.infer(img)[0]

                    boxes = res.boxes.data.cpu().numpy()
                    self._pick_box_process(boxes, cam_id)

                    if self.ALGL_CONFIG.DEBUG:
                        self.res_match[cam_id]["res_img"] = res.plot(line_width=2, )
                        self.res_match[cam_id]['img'] = img

                elif task == "kpts":
                    # 非首层放箱
                    area_dict = {'15': [560, 0, 1360, 960],  # x1, y1, x2, y2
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
                    points = res.keypoints.data.cpu().numpy()[0]  # type: ignore
                    # self._kpts_process(points, cam_id)
                    self._kpts_process_crop(points, cam_id, crop_x1, crop_y1)

                    if self.ALGL_CONFIG.DEBUG:
                        # self.res_match[cam_id]["res_img"] = res.plot(line_width=3,)
                        # self.res_match[cam_id]['img'] = img
                        img[crop_y1:crop_y2, crop_x1:crop_x2] = res.plot(line_width=3, )
                        self.res_match[cam_id]["res_img"] = img
                        self.res_match[cam_id]['img'] = origin_img

                else:
                    print("unkwon task /{}/, init res dict".format(task))
                    self.init_res_dict()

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

    def _kpts_process_crop(self, points, cam_id: str, crop_x1, crop_y1):
        # TODO 一些结果筛选
        if len(points) > 0:
            self.res_match[cam_id]["up_corner"] = tuple([int(points[0][0]) + crop_x1, int(points[0][1]) + crop_y1])
        else:
            self.res_match[cam_id]["up_corner"] = tuple([])

        self.res_match[cam_id]["down_corner"] = tuple([])
        # print("kpts", cam_id, len(points), self.output_queue.qsize(), )
        if len(points) > 3:  # 置信度高的才认为是下层集装箱角点
            up_corner_x, up_corner_y= self.ALGL_CONFIG.LINE_DETECT_CONFIG.OFFSET_CONFIG[self.cam2pos[cam_id]]
            distance_max = float('inf')
            distance_threshold = 150       
            distance = (int(points[3][0]) + crop_x1 - up_corner_x)**2 + (int(points[3][1]) + crop_y1 - up_corner_y)**2 
            if (points[3][2] > 0.5) and (distance < distance_threshold**2) and (distance < distance_max):
                self.res_match[cam_id]["down_corner"] = tuple(
                    [int(points[3][0]) + crop_x1, int(points[3][1]) + crop_y1])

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

    def _land_box_process(self,boxes, cam_id: str, spreader_20_tag=True):

        lane_res_lst = []

        for x1, y1, x2, y2, score, cls_id in boxes:
            # {0: 'box_lane', 1: 'locks', 2: 'target'}
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            w, h = abs(x2 - x1), abs(y2 - y1)
            lane_res_lst.append([cx, cy, w, h, score])

        if len(lane_res_lst) == 0:
            return

        # 筛选逻辑
        # 根据camera_id , 确定返回哪个角点 ， 如C7则对应左上 ， C4对应左下；
        # 根据筛选出来的角点与集装箱角点的像素距离 ， 判断是否返回结果
        # 不再判断box_lane的检出个数
        line_corner = None

        if self.cam2pos[cam_id] == 'LU':
            corner_list = []
            for i in range(len(lane_res_lst)):
                corner_list.append((lane_res_lst[i][0] - lane_res_lst[i][2]/2 , lane_res_lst[i][1] - lane_res_lst[i][3]/2))

            up_corner_x, up_corner_y= self.ALGL_CONFIG.LINE_DETECT_CONFIG.OFFSET_CONFIG["LU"]
            distance_min = float('inf')
            distance_threshold = self.ALGL_CONFIG.LINE_DETECT_CONFIG.DISTANCE_THRESHOLD # 开底粗定位的最大误差（pixel）

            for j in range(len(corner_list)):
                x , y = corner_list[j]
                distance_now = (up_corner_x - x) * (up_corner_x - x) + (up_corner_y - y) * (up_corner_y - y )
                if distance_now < distance_threshold * distance_threshold and distance_now < distance_min:
                    distance_min = distance_now
                    line_corner = tuple([int(x), int(y)])

        elif self.cam2pos[cam_id] == 'LD':
            corner_list = []
            for i in range(len(lane_res_lst)):
                corner_list.append((lane_res_lst[i][0] - lane_res_lst[i][2] / 2 , lane_res_lst[i][1] + lane_res_lst[i][3] / 2))

            up_corner_x, up_corner_y= self.ALGL_CONFIG.LINE_DETECT_CONFIG.OFFSET_CONFIG["LD"]
            distance_min = float('inf')
            distance_threshold = self.ALGL_CONFIG.LINE_DETECT_CONFIG.DISTANCE_THRESHOLD  # 开底粗定位的最大误差（pixel）

            for j in range(len(corner_list)):
                x, y = corner_list[j]
                distance_now = (up_corner_x - x) * (up_corner_x - x) + (up_corner_y - y) * (up_corner_y - y)
                if distance_now < distance_threshold * distance_threshold and distance_now < distance_min:
                    distance_min = distance_now
                    line_corner = tuple([int(x), int(y)])

        elif self.cam2pos[cam_id] == 'RU':
            corner_list = []
            for i in range(len(lane_res_lst)):
                corner_list.append((lane_res_lst[i][0] + lane_res_lst[i][2] / 2, lane_res_lst[i][1] - lane_res_lst[i][3] / 2))

            up_corner_x, up_corner_y= self.ALGL_CONFIG.LINE_DETECT_CONFIG.OFFSET_CONFIG["RU"]
            distance_min = float('inf')
            distance_threshold = self.ALGL_CONFIG.LINE_DETECT_CONFIG.DISTANCE_THRESHOLD  # 开底粗定位的最大误差（pixel）

            for j in range(len(corner_list)):
                x, y = corner_list[j]
                distance_now = (up_corner_x - x) * (up_corner_x - x) + (up_corner_y - y) * (up_corner_y - y)
                if distance_now < distance_threshold * distance_threshold and distance_now < distance_min:
                    distance_min = distance_now
                    line_corner = tuple([int(x), int(y)])

        elif self.cam2pos[cam_id] == 'RD':
            corner_list = []
            for i in range(len(lane_res_lst)):
                corner_list.append((lane_res_lst[i][0] + lane_res_lst[i][2] / 2, lane_res_lst[i][1] + lane_res_lst[i][3] / 2))

            up_corner_x, up_corner_y= self.ALGL_CONFIG.LINE_DETECT_CONFIG.OFFSET_CONFIG["RD"]
            distance_min = float('inf')
            distance_threshold = self.ALGL_CONFIG.LINE_DETECT_CONFIG.DISTANCE_THRESHOLD # 开底粗定位的最大误差（pixel）


            for j in range(len(corner_list)):
                x, y = corner_list[j]
                distance_now = (up_corner_x - x) * (up_corner_x - x) + (up_corner_y - y) * (up_corner_y - y)
                if distance_now < distance_threshold * distance_threshold and distance_now < distance_min:
                    distance_min = distance_now
                    line_corner = tuple([int(x), int(y)])

        if line_corner is not None:
            # self.lstm_input['line'][self.cam2pos[cam_id]].append(line_corner)
            self.res_match[cam_id]['line'] = tuple([line_corner[0], line_corner[1]])
        else:
            self.res_match[cam_id]['line'] = tuple([])

        if self.output_queue.qsize() > 2:
            self.output_queue.get(timeout=0.1)
        self.output_queue.put((cam_id, self.res_match[cam_id]), timeout=0.1)

    def _pick_box_process(self, boxes, cam_id: str, spreader_20_tag=True):

        lock_res_lst = []

        for x1, y1, x2, y2, score, cls_id in boxes:
            # {0: 'box_lane', 1: 'locks', 2: 'target'}
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            w, h = abs(x2 - x1), abs(y2 - y1)
            lock_res_lst.append([cx, cy, w, h, score])

        if len(lock_res_lst) == 0 :
            return

        # TODO 识别超过一个锁孔时，使用别的判断逻辑而不是置信度排序

        if self.cam2pos[cam_id] == 'LU':
            if len(lock_res_lst) > 0:
                up_corner_x, up_corner_y= self.ALGL_CONFIG.LINE_DETECT_CONFIG.OFFSET_CONFIG["LU"]
                sorted_lock_res_lst = sorted(lock_res_lst, 
                        key=lambda it: (it[0] - up_corner_x) ** 2 + (it[1] - up_corner_y) ** 2)
                # sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
                lock_pos = sorted_lock_res_lst[0]
                lock_corner_x = int(lock_pos[0] - (lock_pos[2] / 2))
                lock_corner_y = int(lock_pos[1] - (lock_pos[3] / 2))
                lock_corner = tuple([lock_corner_x, lock_corner_y])

        elif self.cam2pos[cam_id] == 'LD':
            # 锁孔置信度从大到小排序
            if len(lock_res_lst) > 0:
                up_corner_x, up_corner_y= self.ALGL_CONFIG.LINE_DETECT_CONFIG.OFFSET_CONFIG["LD"]
                sorted_lock_res_lst = sorted(lock_res_lst, 
                        key=lambda it: (it[0] - up_corner_x) ** 2 + (it[1] - up_corner_y) ** 2)
                # sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
                lock_pos = sorted_lock_res_lst[0]
                lock_corner_x = int(lock_pos[0] - (lock_pos[2] / 2))
                lock_corner_y = int(lock_pos[1] + (lock_pos[3] / 2))
                lock_corner = tuple([lock_corner_x, lock_corner_y])

        elif self.cam2pos[cam_id] == 'RU':
            # 锁孔置信度从大到小排序
            if len(lock_res_lst) > 0:
                up_corner_x, up_corner_y= self.ALGL_CONFIG.LINE_DETECT_CONFIG.OFFSET_CONFIG["RU"]
                sorted_lock_res_lst = sorted(lock_res_lst, 
                        key=lambda it: (it[0] - up_corner_x) ** 2 + (it[1] - up_corner_y) ** 2)
                # sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
                lock_pos = sorted_lock_res_lst[0]
                lock_corner_x = int(lock_pos[0] + (lock_pos[2] / 2))
                lock_corner_y = int(lock_pos[1] - (lock_pos[3] / 2))
                lock_corner = tuple([lock_corner_x, lock_corner_y])

        elif self.cam2pos[cam_id] == 'RD':
            # 锁孔置信度从大到小排序
            if len(lock_res_lst) > 0:
                up_corner_x, up_corner_y= self.ALGL_CONFIG.LINE_DETECT_CONFIG.OFFSET_CONFIG["RD"]
                sorted_lock_res_lst = sorted(lock_res_lst, 
                        key=lambda it: (it[0] - up_corner_x) ** 2 + (it[1] - up_corner_y) ** 2)
                # sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
                lock_pos = sorted_lock_res_lst[0]
                lock_corner_x = int(lock_pos[0] + (lock_pos[2] / 2))
                lock_corner_y = int(lock_pos[1] + (lock_pos[3] / 2))
                lock_corner = tuple([lock_corner_x, lock_corner_y])

        if lock_corner is not None:
            # self.lstm_input['corner'][self.cam2pos[cam_id]].append(corner_pos)
            self.res_match[cam_id]['lock'] = tuple([lock_corner[0], lock_corner[1]])
        else:
            self.res_match[cam_id]['lock'] = tuple([])

        if self.output_queue.qsize() > 2:
            self.output_queue.get(timeout=0.1)
        self.output_queue.put((cam_id, self.res_match[cam_id]), timeout=0.1)



class StackLandDetectNode(AlgorithmServiceNodeWithExceptionReporter[AlglStackLandDetectConfig]):
    def __init__(self, img_queue_list: list[Queue], res_queue_list: list[Queue], auto_register_devices=False):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(7))

        qos_profile_sensor_data.depth = 1
        self.stack_land_detect_publisher: Publisher = self.create_publisher(
            msg_type=StackLandDetMsg,
            topic="/algl/StackLandDetMsg",
            qos_profile=qos_profile_sensor_data
        )

        self.timer = self.create_timer(
            timer_period_sec=0.06,
            callback=self._timer_callback
        )

        self.img_queue_list = img_queue_list
        self.res_queue_list = res_queue_list

        self.image_process = ImageProcess()

        self.laser_info = -1
        self.plc_info = None
        self.pre_spreader_landed = None
        self.res_dict = {"15": None,
                         "16": None,
                         "17": None,
                         "18": None}
        self.img_cnt = {15: 0, 16: 0, 17: 0, 18: 0}  #
        self.img_dict = {15: None, 16: None, 17: 0, 18: None}  #
        self.land_save, self.save_cnt = False, 0  # 着箱保存的计数器
        self.task_type = None # pick / land / kpts / None
        self.task_state = None
        self.task_object_height:float = 2.6 
        self.vision_land_fault: int = 0
        self._init_exec_status_subscriber()
        self._send_empty_msg()

    def _init_exec_status_subscriber(self, ):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.exec_status_subscriber = self.create_subscription(
            msg_type=ExecStatusMsg, 
            topic="/rtg/task_exec_status", 
            callback=self._exec_status_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

    def _exec_status_callback(self, msg: ExecStatusMsg):
        self.logger.info(f"recv ExecStatusMsg {str(msg)}")
        if (msg.state == "running") and (msg.move_step in ["landing", "picking", "hoist_lowering"]):
            self.task_state = "running"
        else:
            self.task_state = None
            self._send_empty_msg()

        if msg.action_type == 1:
            self.task_type = None 
        elif msg.action_type == 2: # 抓箱
            self.task_type = "pick" 
        elif msg.action_type == 3: # 放箱
            if (msg.tier_no is None) or  (msg.tier_no == "None"): 
                self.task_type = None
            elif msg.tier_no == '1':
                self.task_type = "land"
            else:
                self.task_type = "kpts" 
        # else:
        #     self.task_type = None 
        self.task_object_height = msg.object_height

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            if frame is None:
                return
            if self.plc_info is None:
                self.logger.warning(f"plc info is none")
                return
            if self.task_type is None:
                return
            img = self.image_process.rectify_frame(frame.frame, str(camera_id))

            map_cam = {15: 0, 16: 1, 17: 2, 18: 3}
            queue_id = map_cam[camera_id]
            if self.img_queue_list[queue_id].full():
                self.img_queue_list[queue_id].get(timeout=0.1)
            self.img_queue_list[queue_id].put((img, str(camera_id), self.task_type), timeout=0.1)
            # print("put data", camera_id, self.img_queue_list[queue_id].qsize(), self.task_type, time.time(), )
            # self.img_cnt[camera_id] += 1
            self.img_dict[camera_id] = img
        except Empty:  # qsize为判断后get报错
            self.img_queue_list[queue_id].put((img, str(camera_id), self.task_type), timeout=0.1)
        except Full:
            if self.img_queue_list[queue_id].full():
                self.img_queue_list[queue_id].get(timeout=0.1)
            self.img_queue_list[queue_id].put((img, str(camera_id), self.task_type), timeout=0.1)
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

        # 单点激光已弃用
        self.laser_info = -1  # 未检测        
        # 检测结果复位
        if self.plc_info.spreader_landed == False:
            self.vision_land_fault = 0
        # 检测状态复位
        if self.task_state != "running" and msg.hoist_height > 20.0 and msg.spreader_unlock:
            self.task_type = None
        # 发生着箱动作时保存检测图片
        if (self.pre_spreader_landed == False) and (self.plc_info.spreader_landed == True) \
            and (self.plc_info.spreader_lock == True) and (self.plc_info.trolley_pos > 1.5):
            self.land_save, self.save_cnt = True, 0
            self._check_land_fault()
        if self.land_save and self.plc_info.spreader_landed:
            self.save_cnt += 1
        else:  # 无着箱信号后的
            self.land_save = False
        if self.save_cnt > 2:  # 保持3次再做保存
            self.logger.info("capture land signal, laser_info: {}".format(self.laser_info))
            # self.logger.info("lock corner list, LD-{}, LU-{}, RD-{}, RU-{}".format(self.res_dict["15"]['lock'],
            #                                                                        self.res_dict["18"]['lock'],
            #                                                                        self.res_dict["16"]['lock'],
            #                                                                        self.res_dict["17"]['lock']))
            self._land_result_vis()
            self.land_save, self.save_cnt = False, 0
        self.pre_spreader_landed = copy.deepcopy(self.plc_info.spreader_landed)

    def _sync_callback(self, *msgs):
        pass

    def _rtk_callback(self, msg: RtkMsg):
        raise NotImplementedError

    def _laser_callback(self, msg):
        raise NotImplementedError

    def _check_land_fault(self, ):
        if self.plc_info is None:
            self.logger.warning("_check_land_fault with none plc info")
            return 
        if self.res_dict["15"] is None \
                or self.res_dict["16"] is None \
                or self.res_dict["17"] is None \
                or self.res_dict["18"] is None:
            self.logger.warning("_check_land_fault with none res_dict")
            return  # 未更新识别结果时
        rect_fitter = RectFitter(spreader_20_flag=self.plc_info.spreader_20f, 
                        spreader_40_flag=self.plc_info.spreader_40f, 
                        output_height=self.task_object_height)
        match self.task_type:
            case "land":
                x, y, theta = rect_fitter.fit(
                    lu = self.res_dict["18"]['line'], 
                    ld = self.res_dict["15"]['line'],
                    ru = self.res_dict["17"]['line'], 
                    rd = self.res_dict["16"]['line'], 
                )
                left_yratio, right_yratio = rect_fitter.cal_line_ratio(
                    lu = self.res_dict["18"]['line'], 
                    ld = self.res_dict["15"]['line'],
                    ru = self.res_dict["17"]['line'], 
                    rd = self.res_dict["16"]['line'], 
                )

                self.logger.info(f"land position, x={x}, y={y}, theta={theta}, left_yratio={left_yratio}, right_yratio={right_yratio}")
                if (abs(x) > 0.035) or (abs(y) > 0.035) or abs(theta) > 0.009 or (not(0.5<left_yratio<2.0)) or (not(0.5<right_yratio<2.0)):
                    self.vision_land_fault = 1
                    self.logger.error(f"set vision_land_fault={self.vision_land_fault}")
            case "kpts":
                x, y, theta = rect_fitter.fit(
                    lu = self.res_dict["18"]['lock'], 
                    ld = self.res_dict["15"]['lock'],
                    ru = self.res_dict["17"]['lock'], 
                    rd = self.res_dict["16"]['lock'], 
                )
                self.logger.info(f"land position, x={x}, y={y}, theta={theta}")
                if (abs(x) > 0.035) or (abs(y) > 0.025) or abs(theta) > 0.05:
                    self.vision_land_fault = 2
                    self.logger.error(f"set vision_land_fault={self.vision_land_fault}")
            case _:
                # TODO 一些非任务模式下的补全
                if self.plc_info.hoist_height < 3.0 and self.plc_info.trolley_pos > 2.5 and self.plc_info.spreader_lock:
                    x, y, theta = rect_fitter.fit(
                        lu = self.res_dict["18"]['line'], 
                        ld = self.res_dict["15"]['line'],
                        ru = self.res_dict["17"]['line'], 
                        rd = self.res_dict["16"]['line'], 
                    )
                    left_yratio, right_yratio = rect_fitter.cal_line_ratio(
                        lu = self.res_dict["18"]['line'], 
                        ld = self.res_dict["15"]['line'],
                        ru = self.res_dict["17"]['line'], 
                        rd = self.res_dict["16"]['line'], 
                    )

                    self.logger.info(f"land position, x={x}, y={y}, theta={theta}, left_yratio={left_yratio}, right_yratio={right_yratio}")
                    if (abs(x) > 0.035) or (abs(y) > 0.035) or abs(theta) > 0.009 or (not(0.5<left_yratio<2.0)) or (not(0.5<right_yratio<2.0)):
                        self.vision_land_fault = 1
                        self.logger.error(f"set vision_land_fault={self.vision_land_fault}")

                elif self.plc_info.hoist_height > 3.0 and self.plc_info.trolley_pos > 2.5 and self.plc_info.spreader_lock:
                    x, y, theta = rect_fitter.fit(
                        lu = self.res_dict["18"]['lock'], 
                        ld = self.res_dict["15"]['lock'],
                        ru = self.res_dict["17"]['lock'], 
                        rd = self.res_dict["16"]['lock'], 
                    )
                    self.logger.info(f"land position, x={x}, y={y}, theta={theta}")
                    if (abs(x) > 0.035) or (abs(y) > 0.025) or abs(theta) > 0.05:
                        self.vision_land_fault = 2
                        self.logger.error(f"set vision_land_fault={self.vision_land_fault}")
                    

    def _send_empty_msg(self, ):
        msg = StackLandDetMsg()
        msg.corner_ld = []
        msg.corner_lu = []
        msg.corner_rd = []
        msg.corner_ru = []
        msg.has_corner = False

        msg.line_ld = []
        msg.line_lu = []
        msg.line_rd = []
        msg.line_ru = []
        msg.has_line = False

        msg.laser_info = self.laser_info
        msg.vision_land_fault = self.vision_land_fault
        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"stack_land_detect_frame"
        msg.header = msg_header

        self.stack_land_detect_publisher.publish(msg)
        temp = {
            'img': None,
            "res_img": None,
            'up_corner': [],
            'down_corner': [],
            'lock': [],
            'line': [],
        }
        self.res_dict = {"15": temp,
                         "16": temp,
                         "17": temp,
                         "18": temp}

    def _timer_callback(self):
        try:
            for i in range(4):
                if self.res_queue_list[i].qsize() == 0:
                    continue
                (cam_id, res_dict) = self.res_queue_list[i].get(timeout=0.1)
                self.res_dict[cam_id] = res_dict
                # print("get res", cam_id, time.time(), self.res_queue_list[i].qsize())
            # print(self.img_cnt)

            if self.res_dict["15"] is None \
                    or self.res_dict["16"] is None \
                    or self.res_dict["17"] is None \
                    or self.res_dict["18"] is None:
                return  # 未更新识别结果时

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
            msg.vision_land_fault = self.vision_land_fault
            msg_header = Header()
            msg_header.stamp = self.get_clock().now().to_msg()
            msg_header.frame_id = f"stack_land_detect_frame"
            msg.header = msg_header

            self.stack_land_detect_publisher.publish(msg)
        except:
            self.logger.warning("save land res failed, {}".format(traceback.format_exc()))

    def _land_result_vis(self):
        try:
            save_dir = f'./debug_img_save/stack_land/{datetime.now().strftime("%Y_%m_%d_%H_%M_%S.%f")[:-3]}_{self.task_type}_{self.vision_land_fault}'
            os.makedirs(save_dir, exist_ok=True)
            merge_match = {
                15: [0, 1120, 680, 1360],
                16: [1120, 2240, 680, 1360],
                17: [1120, 2240, 0, 680],
                18: [0, 1120, 0, 680],
            }
            merge_w, merge_h = 2240, 1360  # 原图1920*1080， 400/200
            img_merge = np.zeros((merge_h, merge_w, 3), dtype=np.uint8)
            for item in self.img_dict.keys():
                if self.img_dict[item] is not None:
                    temp_img = copy.deepcopy(self.img_dict[item])
                    img_pth = os.path.join(save_dir, f"{item}.jpg")
                    cv2.imwrite(img_pth, temp_img)
                    cam_id_str = str(item)
                    if len(self.res_dict[cam_id_str]['up_corner']) > 0:
                        cv2.circle(temp_img, (self.res_dict[cam_id_str]['up_corner'][0],
                                              self.res_dict[cam_id_str]['up_corner'][1]),
                                   radius=5, color=(255, 0, 0), thickness=-1)
                    if len(self.res_dict[cam_id_str]['down_corner']) > 0:
                        cv2.circle(temp_img, (self.res_dict[cam_id_str]['down_corner'][0],
                                              self.res_dict[cam_id_str]['down_corner'][1]),
                                   radius=5, color=(0, 255, 0), thickness=-1)
                    if len(self.res_dict[cam_id_str]['lock']) > 0:
                        cv2.circle(temp_img,
                                   (self.res_dict[cam_id_str]['lock'][0], self.res_dict[cam_id_str]['lock'][1]),
                                   radius=5, color=(0, 0, 255), thickness=-1)
                    if len(self.res_dict[cam_id_str]['line']) > 0:
                        cv2.circle(temp_img,
                                   (self.res_dict[cam_id_str]['line'][0], self.res_dict[cam_id_str]['line'][1]),
                                   radius=5, color=(0, 255, 128), thickness=-1)
                    img_merge[merge_match[item][2]:merge_match[item][3],
                    merge_match[item][0]:merge_match[item][1]] = temp_img[200:-200, 400:-400]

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

    stack_land_detect_node = StackLandDetectNode(img_queue_list, res_queue_list)
    workers = [StackLandImageProcess(img_queue_list[i], res_queue_list[i], i, stack_land_detect_node.ALGL_CONFIG) for i
               in range(4)]
    for w in workers:
        w.start()

    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(stack_land_detect_node, freq=0.05, spin_interval=0)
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