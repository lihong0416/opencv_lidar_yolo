import traceback
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package import plc_utils
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
from algorithms_package.configs import config_det_truck_lift, config_det_c22_plate, config_det_c2_plate
from rtg_common_package.base.camera_base import FrameStruct
import rclpy
from livox_interfaces.msg import CustomMsg as LidarCustomMsg
from sensor_device_interfaces.msg import CameraMsg
from rtg_algorithm_interfaces.msg import SideSafetyMsg, RecognizeResult, ImageData, GuidTask, ExecStatusMsg
from rclpy.publisher import Publisher
from rtg_common_package.lidar_utils import custom_to_pcd
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
from std_msgs.msg import Header
from rclpy.qos import qos_profile_sensor_data
import queue
import threading
import time
from algorithms_package.algl_utils.config_util import get_algl_config
from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig
from algorithms_package.algl_utils.ImageProcess import ImageProcess
import random
import cv2
import os
import copy
import numpy as np
import math
from matplotlib.path import Path as MPLPath


def is_point_in_mask(point, mask_points):
    """
    判断某个点是否在多边形区域内
    mask_points为多边形顶点组成的数组，(N, 2) array
    point : (float, float)，元组形式
    """
    polygon = MPLPath(mask_points)
    flag = polygon.contains_point(point)  # 返回True或者False
    return flag


def get_config_C22(is_tall, ALGL_CONFIG: AlglSideSafetyConfig):   
    """从配置文件获取防压导板检测配置"""
    fya_config = ALGL_CONFIG.FYA_DAOBA_CONFIG
    
    # 获取检测区域
    small_area = np.array(fya_config['small_area']).reshape(-1, 2)
    big_area = np.array(fya_config['big_area']).reshape(-1, 2)
    
    # 根据集装箱类型获取配置
    if is_tall:  # 高箱
        container_config = fya_config['tall_container']
    else:  # 普通箱
        container_config = fya_config['normal_container']
    
    config_info = {
        'small_area': small_area,       # 只包含电气房侧20尺集装箱对应的导板
        'big_area': big_area,           # 包含电气房侧所有导板
        'obj_h': container_config['obj_h'],                 # 吊具下降到 obj_h 时,集装箱底面与长导板之间距离大概10cm， 在该高度左右进行检测
        'pixel_dis': container_config['pixel_dis'],         # 吊具上两个梯子下边缘中心点连线的中心点到集装箱下边缘之间的像素距离
        'pixel_daoban': fya_config['pixel_daoban'],   # 像素距离阈值：超过该值，动力房侧导板不安全
        'long_daoban': fya_config['long_daoban'],     # 检测框宽度大于该值即为长导板
        'angle': fya_config['angle']                       # 集装箱偏转与集卡停放偏转的最大容忍角度
    }
    return config_info


def get_camera_info(camera, ALGL_CONFIG: AlglSideSafetyConfig):
    """从配置文件获取相机内参信息"""
    camera_config = ALGL_CONFIG.CAMERA_CONFIG[camera]
    return camera_config['matrix'], camera_config['dist_coeffs']


def rectify_C22(img, camera_matrix, dist_coeffs):
    h, w = img.shape[:2]
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), alpha=1, centerPrincipalPoint=True)
    undistorted = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_camera_matrix)
    return undistorted[335:1860, 200:3730]


def get_angle(point1, point2):
    """
    计算两点连线与水平方向的夹角
    """
    x1, y1 = point1
    x2, y2 = point2
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad)
    # 将角度限制在[-90, 90]范围内
    if angle_deg > 90:
        angle_deg -= 180
    elif angle_deg < -90:
        angle_deg += 180
    return angle_deg

def get_center_point(obj_list, img0, center_pos):
    """
    两个检测框上或下边缘的中心点连线的中心点
    连线与水平方向的夹角
    """
    # obj_list 长度为2：[x1, y1, x2, y2]
    obj1_x = (obj_list[0][0] + obj_list[0][2])/2
    obj2_x = (obj_list[-1][0] + obj_list[-1][2])/2
    if center_pos == 'up':       # 检测框上边缘
        obj1_y = obj_list[0][1]
        obj2_y = obj_list[-1][1]
    if center_pos == 'down':     # 检测框下边缘
        obj1_y = obj_list[0][3]
        obj2_y = obj_list[-1][3]
    x = (float(obj1_x) + float(obj2_x))/2
    y = (float(obj1_y) + float(obj2_y))/2
    cv2.line(img0, (int(obj1_x), int(obj1_y)), (int(obj2_x), int(obj2_y)), (0, 0, 255), thickness=2)
    # 计算连线与水平方向夹角
    angle_deg = get_angle((obj1_x, obj1_y), (obj2_x, obj2_y))
    return x, y, angle_deg, img0


class SideSafetyNode(AlgorithmServiceNodeWithExceptionReporter[AlglSideSafetyConfig]):
    def __init__(self):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()

        super().__init__(self.alg_dao.get_by_id(5))

        self._init_guid_task_subscriber()
        self._init_exec_status_subscriber()

        self.guid_task = None
        # 测试用
        self.guid_task = GuidTask(
            in_guid=True, # 引导状态
            lane_id='00', # 车道号 
            pick_or_drop=1, # 抓放箱 1-pick 2-drop
            truck_id='JV1', # 
            ignore_truck=False,
            cntr_size=20,
            truck_pos='rear', # front
            truck_type='ITK'
        )
        self.exec_status = None
        self.object_height = 0.0  # 箱高信息
        self.is_tall = False      # 是否高箱
        qos_profile_sensor_data.depth=1
        self.side_safety_publisher: Publisher = self.create_publisher(
            msg_type=SideSafetyMsg,
            topic="/algl/SideSafetyMsg",
            qos_profile=qos_profile_sensor_data
        )

        self.truck_lift_detector = YOLOv5Detector.from_config(config_det_truck_lift)
        self.c2daoban_detector = YOLOv5Detector.from_config(config_det_c2_plate)
        self.c22daoban_detector = YOLOv5Detector.from_config(config_det_c22_plate)

        self.plc_info: PlcRtgStatus | None = None

        self.image_process = ImageProcess()

        self.c2_res = -1
        self.c22_res = -1
        self.anti_truck_board_smash_c2 = 0
        self.anti_truck_board_smash_c22 = 0

        self.truck_lift_res_pos = {
            '25':{
                'lock_button':[],
                'guide': [],
                'keyhole': [],
                'outside_guide': []
            },
            '26':{
                'lock_button':[],# 锁钮
                'guide': [], # 导板
                'keyhole': [], # 锁孔
                'outside_guide': [] # 外集卡_锁头位置
            },
            '27':{
                'lock_button':[],
                'guide': [],
                'keyhole': [],
                'outside_guide': []
            },
            '28':{
                'lock_button':[],
                'guide': [],
                'keyhole': [],
                'outside_guide': []
            }
        }

        self.button_loc = {
            '25':[],
            '26':[],
            '27':[],
            '28':[]
        }

        self.landed_pos = {
            '25':{
                'guide':[],
                'cntr_hole':0
            },
            '26':{
                'guide':[],
                'cntr_hole':0
            },
            '27':{
                'guide':[],
                'cntr_hole':0
            },
            '28':{
                'guide':[],
                'cntr_hole':0
            }
        }

        self.anti_truck_lift = 0
        self.old_anti_truck_lift = 0

        self.c2_queue = queue.Queue(maxsize=1)
        self.c22_queue = queue.Queue(maxsize=1)
        self.c14_det_queue = queue.Queue(maxsize=1)
        self.c15_det_queue = queue.Queue(maxsize=1)
        self.c16_det_queue = queue.Queue(maxsize=1)
        self.c17_det_queue = queue.Queue(maxsize=1)

        self.container_lock = {
            'item':'container_lock',
            'state':0,
            'confident':0.0,
            'result':'0',
            'images':{
                'image': '',
                'datetime': 0
            }
        }
        self.old_container_lock = {
            'item':'container_lock',
            'state':0,
            'confident':0.0,
            'result':'0',
            'images':{
                'image': '',
                'datetime': 0
            }
        }

        self.class_colors = self.ALGL_CONFIG.CLASS_COLOR

        threading.Thread(target=self._process_truck_lift_images, daemon=True).start()
        # threading.Thread(target=self._process_c22daoban_images, daemon=True).start()
        # threading.Thread(target=self._process_c2daoban_images, daemon=True).start()

    def refresh_truck_lift_res_pos(self):
        self.truck_lift_res_pos = {
            '25':{
                'lock_button':[],
                'guide': [],
                'keyhole': [],
                'outside_guide': []
            },
            '26':{
                'lock_button':[],# 锁钮
                'guide': [], # 导板
                'keyhole': [], # 锁孔
                'outside_guide': [] # 外集卡_锁头位置
            },
            '27':{
                'lock_button':[],
                'guide': [],
                'keyhole': [],
                'outside_guide': []
            },
            '28':{
                'lock_button':[],
                'guide': [],
                'keyhole': [],
                'outside_guide': []
            }
        }


    def _init_guid_task_subscriber(self, ):
        cb_group = MutuallyExclusiveCallbackGroup()
        qos_profile_sensor_data.depth=1
        self.truck_detect_subscriber = self.create_subscription(
            msg_type=GuidTask, 
            topic="/algl/GuidTask", 
            callback=self._guid_task_callback,
            qos_profile=qos_profile_sensor_data, 
            callback_group=cb_group
        )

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

    def _guid_task_callback(self, msg:GuidTask):
        # bool in_guid # 是否处于引导任务中
        # string lane_id # 车道id 默认为0
        # int32 pick_or_drop # 抓箱or放箱 抓放类型 1=抓 2=放
        # string truck_id # 任务中集卡车号
        # bool ignore_truck # 是否忽略集卡车号进行引导
        # int32 cntr_size # 20/40/45
        # string truck_pos # front=前 center=中 rear=后
        # string truck_type # ITK内集卡，OTK外集卡，AIV无人车
        self.guid_task = msg

    def _exec_status_callback(self, msg: ExecStatusMsg):
        """执行状态消息回调，获取箱高信息"""
        self.exec_status = msg
        if hasattr(msg, 'object_height') and msg.object_height > 0:
            self.object_height = msg.object_height
            # 根据箱高判断是否为高箱（阈值可调整）
            self.is_tall = self.object_height > 2.8
            self.logger.info(f"执行状态更新：箱高={self.object_height:.2f}m, 是否高箱={self.is_tall}")
        else:
            self.object_height = 0.0
            self.is_tall = False

    def _process_truck_lift_images(self, ):
        while True:
            imgs = []
            cam_ids = []
            queues = [
                (self.c14_det_queue, '25'),
                (self.c15_det_queue, '26'),
                (self.c16_det_queue, '27'),
                (self.c17_det_queue, '28')
            ]

            for cam_queue, cam_id in queues:
                try:
                    img = cam_queue.get(timeout=1)
                    imgs.append(img)
                    cam_ids.append(cam_id)
                except queue.Empty:
                    time.sleep(0.05)
                    continue
                except Exception as e:
                    self.logger.error(f"[truck_lift] queue get error: {e}")

            if len(imgs) > 0:
                res_cnt = 0
                try:
                    obj_lsts = self.truck_lift_detector.infer(imgs)  # 一次性推理
                    for obj_lst, cam_id, img in zip(obj_lsts, cam_ids, imgs):
                        if len(obj_lst) > 0:
                            res_cnt += 1
                            res_cnt = min(res_cnt, 5)
                            self._debug_img_save(img, obj_lst, cam_id)
                            self.truck_lift_obj_process(obj_lst, cam_id, img)
                            # self._judge_truck_lift(cam_id)
                            if self.guid_task is not None:
                                if self.guid_task.truck_type.lower() == 'otk' and self.guid_task.pick_or_drop == 2:
                                    self._otk_protect(cam_id)
                        else:
                            res_cnt -= 1
                            res_cnt = max(res_cnt, 0)
                            if res_cnt ==0:
                            # TODO 开锁时才释放
                                self.container_lock = {
                                'item':'container_lock',
                                'state':0,
                                'confident':0.0,
                                'result':'0',
                                'images':{
                                    'image': '',
                                    'datetime': 0}
                            }
                            if self.old_container_lock['result'] != '0':
                                self.old_container_lock = self.container_lock
                                self.send_msg()
                        self.refresh_truck_lift_res_pos()
                except Exception as e:
                    self.logger.error(f"[truck_lift] infer error: {traceback.format_exc()}")
            else:
                time.sleep(0.04)

    def truck_lift_obj_process(self, obj_lst, cam, img):
        # 锁钮：lock_button,导板：guide，锁孔：keyhole，外集卡导板：outside_guide
        lock_cnt = 0
        for class_id, class_name, score, p1p2, oxywh in obj_lst:
            self.truck_lift_res_pos[cam][class_name].append(oxywh[:2])

            if class_name == 'lock_button':
                lock_cnt += 1
                img_pth, time_stamp = self.image_process._save_yolo_img(obj_lst, img, self.get_name(), cam)
                self.container_lock = {
                        'item':'container_lock',
                        'state':1,
                        'confident':score,
                        'result':'1',
                        'images':{
                            'image': img_pth,
                            'datetime': time_stamp}
                    }
                if self.old_container_lock['result'] != '1':
                    self.old_container_lock = self.container_lock
                    self.send_msg()
        if lock_cnt > 0:
            self.send_msg()
            map_loc = {"25": "left 40/45", "26": "left 20", "27": "right 20", "28": "right 40/45"}
                   
            self.logger.warning("cam {} lock cnt= {}".format(map_loc[cam], lock_cnt)) 
            self.logger.warning("lidar {} lock cnt= {}".format(map_loc[cam], lock_cnt)) 


    def _judge_truck_lift(self, cam):
        if self.plc_info is not None:
            trolley_pos = self.plc_info.trolley_pos
            hoist_height = self.plc_info.hoist_height
            spreader_lock = self.plc_info.spreader_lock
            spreader_unlock = self.plc_info.spreader_unlock
            hoist_velocity = self.plc_info.hoist_velocity
            spreader_landed = self.plc_info.spreader_landed
        else:
            # print('PLC IS NONE')
            return
        # 当吊具在车道侧且低于6m
        if trolley_pos < 3 and hoist_height < 6:
            res = self.truck_lift_res_pos[cam]
            if len(res['guide']) > 1:
                # 按x排序，
                sorted_x_lst = sorted(res['guide'], key=lambda x: x[0], reverse=True)
                guide_left = sorted_x_lst[0]
                guide_right = sorted_x_lst[1]
                guide = [guide_left, guide_right]

            if len(res['keyhole']) > 1:
                sorted_x_lst = sorted(res['keyhole'], key=lambda x: x[0], reverse=True)
                keyhole_left = sorted_x_lst[0]
                keyhole_right = sorted_x_lst[1]
                cntr_hole = [keyhole_left, keyhole_right]

            guide = [res['guide'] if res['guide'] else res['outside_guide']]
            cntr_hole = [res['lock_button'] if res['lock_button'] else res['keyhole']]

            if spreader_landed is True:
                if len(guide) > 1:
                    self.landed_pos[cam]['guide'] = [guide[0][1], guide[1][1]]
                else:
                    self.landed_pos[cam]['guide'] = [guide[0][1]]

                if len(cntr_hole) > 1:
                    self.landed_pos[cam]['cntr_hole'] = [cntr_hole[0][1], cntr_hole[1][1]]
                else:
                    self.landed_pos[cam]['cntr_hole'] = [cntr_hole[0][1]]

            if self.landed_pos[cam]['guide'] == 0 or self.landed_pos[cam]['cntr_hole'] == 0:
                return

            if guide and cntr_hole:
                if hoist_velocity > 0:
                    if spreader_lock:
                        if len(guide) > 1 and len(self.landed_pos[cam]['guide']) > 1:
                            if self.landed_pos[cam]['guide'][0] - guide[0][1] > 30:
                                self.anti_truck_lift = 1
                            elif self.landed_pos[cam]['guide'][1] - guide[1][1] > 30:
                                self.anti_truck_lift = 1
                            else:
                                self.anti_truck_lift = 0
                        else:
                            if self.landed_pos[cam]['guide'][0] - guide[0][1] > 30:
                                self.anti_truck_lift = 1
                            else:
                                self.anti_truck_lift = 0
                    elif spreader_unlock:
                        if len(cntr_hole) > 1 and len(self.landed_pos[cam]['cntr_hole']) > 1:
                            if self.landed_pos[cam]['cntr_hole'][0] - cntr_hole[0][1] > 30:
                                self.anti_truck_lift = 1
                            elif self.landed_pos[cam]['cntr_hole'][1] - cntr_hole[1][1] > 30:
                                self.anti_truck_lift = 1
                            else:
                                self.anti_truck_lift = 0
                        else:
                            if self.landed_pos[cam]['cntr_hole'][0] - cntr_hole[0][1] > 30:
                                self.anti_truck_lift = 1
                            else:
                                self.anti_truck_lift = 0
                        if len(guide) > 1 and len(self.landed_pos[cam]['guide']) > 1:
                            if self.landed_pos[cam]['guide'][0] - guide[0][1] > 30:
                                self.anti_truck_lift = 1
                            elif self.landed_pos[cam]['guide'][1] - guide[1][1] > 30:
                                self.anti_truck_lift = 1
                            else:
                                self.anti_truck_lift = 0
                        else:
                            if self.landed_pos[cam]['guide'][0] - guide[0][1] > 30:
                                self.anti_truck_lift = 1
                            else:
                                self.anti_truck_lift = 0
                
                    if self.old_anti_truck_lift != self.anti_truck_lift:
                        self.old_anti_truck_lift = self.anti_truck_lift
                        self.send_msg()
                else:
                    self.anti_truck_lift = 0           
            # 如果没识别到
            else:
                return
       # 在范围外，跳过
        else:
            self.anti_truck_lift = 0
            return


    def _otk_protect(self, cam):
        if self.plc_info is not None:
            trolley_pos = self.plc_info.trolley_pos
            hoist_height = self.plc_info.hoist_height
            spreader_lock = self.plc_info.spreader_lock
            spreader_unlock = self.plc_info.spreader_unlock
            hoist_velocity = self.plc_info.hoist_velocity
            spreader_landed = self.plc_info.spreader_landed
        else:
            return
        # 当着箱灯亮的时候，判断有没有检测到外集卡锁头
        if spreader_landed:
            if len(self.truck_lift_res_pos[cam]['out_side_lock']) > 0:
                self.anti_truck_board_smash_c22 = 1
                self.send_msg()

    def c22daoban_obj_process(self, obj_lst):
        if self.plc_info is not None:
            trolley_pos = self.plc_info.trolley_pos
            hoist_height = self.plc_info.hoist_height
            spreader_lock = self.plc_info.spreader_lock
            spreader_unlock = self.plc_info.spreader_unlock
            hoist_velocity = self.plc_info.hoist_velocity
            spreader_landed = self.plc_info.spreader_landed
        else:
            return
        
        if self.guid_task is not None:
            action = 'pick' if self.guid_task.pick_or_drop == 1 else 'drop'
            truck_type = self.guid_task.truck_type.lower()  # itk / otk
            if truck_type == 'otk' or action == 'pick':
                return
        else:
            return

        # 在车道侧向下的过程中 带箱
        if trolley_pos < 3 and hoist_height < 6 and spreader_lock:
            if hoist_velocity < 0:
                # for class_id, class_name, score, p1p2, oxywh in obj_lst:
                target_elements = [item for item in obj_lst if item[1] == 'target']
                if len(target_elements) >= 4:
                    self.c22_res = 0
                else:
                    self.c22_res += 1
                # 连续10帧识别数不足
                if self.c22_res > 10:
                    self.anti_truck_board_smash_c22 = 1
                    self.send_msg()
                else:
                    self.anti_truck_board_smash_c22 = 0
        else:
            # 出了这个范围不做判断
            self.anti_truck_board_smash_c22 = 0

    def _process_c22daoban_images(self,):
        while True:
            time.sleep(0.04)
            for cam_queue, cam_id in [(self.c22_queue, '38')]:
                try:
                    img = cam_queue.get_nowait()
                    obj_lst = self.c22daoban_detector.infer([img])
                    if len(obj_lst[0]) > 0:
                        self.c22daoban_obj_process(obj_lst[0])
                        self._debug_img_save(img, obj_lst[0], cam_id)
                except queue.Empty:
                    continue
                except Exception as e:
                    self.logger.error(f"[fangyadaoban] error: {e}")

    def c2daoban_obj_process(self, obj_lst):
        if self.plc_info is not None:
            trolley_pos = self.plc_info.trolley_pos
            hoist_height = self.plc_info.hoist_height
            spreader_lock = self.plc_info.spreader_lock
            spreader_unlock = self.plc_info.spreader_unlock
            hoist_velocity = self.plc_info.hoist_velocity
            spreader_landed = self.plc_info.spreader_landed
        else:
            return
        
        if self.guid_task is not None:
            action = 'pick' if self.guid_task.pick_or_drop == 1 else 'drop'
            truck_type = self.guid_task.truck_type.lower()  # itk / otk
            if truck_type == 'otk' or action == 'pick':
                return
        else:
            return
        # 在车道侧向下的过程中 带箱
        if trolley_pos < 3 and hoist_height < 6 and spreader_lock:
            if hoist_velocity < 0:
                target_elements = [item for item in obj_lst if item[1] == 'target']
                if len(target_elements) >= 4:
                    self.c2_res = 0
                else:
                    self.c2_res += 1

                if self.c2_res > 10:
                    self.anti_truck_board_smash_c2 = 1
                    self.send_msg()
                else:
                    self.anti_truck_board_smash_c2 = 0
        else:
            # 出了这个范围不做判断
            self.anti_truck_board_smash_c22 = 0

    def _debug_img_save(self, img, obj, cam):                   
        save_dir = f'./debug_img_save/side_safety/'
        os.makedirs(save_dir, exist_ok=True)
        debug_img = copy.deepcopy(img)
        for class_id, class_name, score, p1p2, oxywh in obj:
            color = self.class_colors[class_name]
            
            debug_img = cv2.rectangle(debug_img, (p1p2[0], p1p2[1]), (p1p2[2], p1p2[3]), color, 5)
        
            # 绘制类别名称和置信度
            debug_img = cv2.putText(debug_img, f"{class_name}:{score:.2f}", (p1p2[2], p1p2[3]), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
        debug_img = cv2.resize(debug_img, (1280, 960))
        cv2.imwrite(os.path.join(save_dir, f'{cam}_side_safety.jpg'), debug_img)

    def _process_c2daoban_images(self,):
        while True:
            time.sleep(0.04)
            for cam_queue, cam_id in [(self.c2_queue, '13')]:
                try:
                    img = cam_queue.get_nowait()
                    obj_lst = self.c2daoban_detector.infer([img])
                    if len(obj_lst[0]) > 0:
                        self.c2daoban_obj_process(obj_lst[0])
                        self._debug_img_save(img, obj_lst[0], cam_id)
                except queue.Empty:
                    continue
                except Exception as e:
                    self.logger.error(f"[jkfangdiaoqi] error: {e}")

    def _process_fya_daoban_images(self):
        """处理防压导板检测图像"""
        self.logger.info("防压导板检测线程已启动")
        while True:
            try:
                img = self.fya_daoban_queue.get(timeout=0.1)
                self._detect_fya_daoban_frame(img)
            except queue.Empty:
                time.sleep(0.01)
                continue
            except Exception as e:
                self.logger.error(f"防压导板检测错误: {e}")

    def _detect_fya_daoban_frame(self, img):
        """防压导板单帧检测逻辑"""
        try:
            # 检查集卡引导任务和PLC状态
            if not self._check_fya_daoban_conditions():
                return
            
            # 条件满足，开始检测并输出详细状态
            self.logger.info("开始防压导板检测...")
            
            # 获取相机信息并进行图像校正
            camera_matrix, dist_coeffs = get_camera_info('C22', self.ALGL_CONFIG)
            # img0 = rectify_C22(img, camera_matrix, dist_coeffs)
            img0 = img
            # 从PLC获取真实的吊具高度
            if self.plc_info is not None:
                spreader_h = self.plc_info.hoist_height
            
            # 从集卡引导任务获取集装箱信息
            if self.guid_task is not None:
                cntr_size = self.guid_task.cntr_size
                if cntr_size == 20:
                    cntr_type = 'cntr_20'
                elif cntr_size == 40:
                    cntr_type = 'cntr_40'
                elif cntr_size == 45:
                    cntr_type = 'cntr_45'
            
            # 初始化检测状态 - 默认安全，只有检测到危险时才设为不安全
            is_safety_elec = True      # 电气房侧是否安全，默认安全
            is_safety_power = True     # 动力房侧是否安全，默认安全
            is_safety = True           # 总体安全状态，默认安全
            is_frame_safety = True     # 当前帧是否安全
            is_tall = self.is_tall    # 使用从ExecStatusMsg获取的真实箱高信息
            cntr_angle = 0             # 获取吊具偏转角度作为集装箱偏转角度
            truck_angle = 0            # 集卡停放的偏转角度

            all_target_list = []
            long_target_list = []  # 长导板列表
            flag_list = []  # 梯子列表
            config_info = get_config_C22(is_tall, self.ALGL_CONFIG)
            small_area = config_info['small_area']
            big_area = config_info['big_area']

            # 绘制检测区域
            if cntr_type == 'cntr_20':
                cv2.polylines(img0, [small_area], True, (0, 0, 255), 3)
                cv2.polylines(img0, [big_area], True, (0, 0, 255), 3)
            else:
                cv2.polylines(img0, [big_area], True, (0, 0, 255), 3)

            # 执行推理
            obj_lst = self.fya_daoban_detector.infer([img0])
            
            # 检查高度范围 - 吊具下降到某一高度开始检测
            if spreader_h > config_info['obj_h']:
                return

            # 检查检测结果是否有效
            if len(obj_lst) == 0 or obj_lst[0] is None or len(obj_lst[0]) == 0:
                self.logger.info("防压导板检测：没有检测到任何目标，保持默认安全状态")
                # 没有检测到目标时，保持默认安全状态
                self.fya_daoban_safety = True
                self.fya_daoban_safety_elec = True
                self.fya_daoban_safety_power = True
                return
            
            self.logger.info(f"防压导板检测：检测到{len(obj_lst[0])}个目标")
            
            # 处理检测结果
            for class_id, class_name, score, p1p2, oxywh in obj_lst[0]:
                x1, y1, x2, y2 = p1p2
                xo, yo, w, h = oxywh
                
                if class_name == 'target':
                    if is_point_in_mask((xo, yo), big_area):
                        all_target_list.append([x1, y1, x2, y2])
                        if cntr_type == 'cntr_20':
                            if is_point_in_mask((xo, yo), small_area):
                                if w > config_info['long_daoban']:    # 长导板
                                    long_target_list.append([x1, y1, x2, y2])
                        else:
                            if w > config_info['long_daoban']:
                                long_target_list.append([x1, y1, x2, y2])
                
                if class_name == 'corner':  
                    flag_list.append([x1, y1, x2, y2])
                
                # 绘制检测框
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                content = class_name + ':' + f'{score:.3f}'
                cv2.rectangle(img0, (x1, y1), (x2, y2), (0, 255, 0), thickness=2)
                cv2.putText(img0, content, (x1, y1-3), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 255, 0), thickness=2)

            # 根据新逻辑判断电气房侧安全状态
            if len(all_target_list) <= 1:
                if len(long_target_list) == 0:
                    is_safety_elec = False
                    is_safety_power = True
                    is_frame_safety = False
                    self.logger.info("防压导板检测：电气房侧不安全 (没有检测到长导板)")
                if len(long_target_list) == 1:
                    point1 = (long_target_list[0][0], long_target_list[0][3])
                    point2 = (long_target_list[0][2], long_target_list[0][3])
                    truck_angle = get_angle(point1, point2)
                    if cntr_type == 'cntr_20':
                        is_safety_elec = True
                        self.logger.info("防压导板检测：电气房侧安全 (20尺箱，检测到1个长导板)")
                    else:
                        is_safety_elec = False
                        is_safety_power = True
                        is_frame_safety = False
                        self.logger.info("防压导板检测：电气房侧不安全 (40/45尺箱，需要至少2个长导板，检测到1个)")

            if len(all_target_list) >= 2:
                if len(long_target_list) > 0:
                    sorted_long_target = sorted(long_target_list, key=lambda x: x[0])  # 按x1升序排序
                    if cntr_type == 'cntr_20':
                        if len(long_target_list) >= 1:
                            is_safety_elec = True
                            self.logger.info(f"防压导板检测：电气房侧安全 (20尺箱，检测到{len(long_target_list)}个长导板)")
                    else:
                        if len(long_target_list) >= 2:
                            is_safety_elec = True
                            self.logger.info(f"防压导板检测：电气房侧安全 (40/45尺箱，检测到{len(long_target_list)}个长导板)")
                        else:
                            is_safety_elec = False
                            is_safety_power = True
                            is_frame_safety = False
                            self.logger.info(f"防压导板检测：电气房侧不安全 (40/45尺箱，需要至少2个长导板，检测到{len(long_target_list)}个)")
                else:
                    is_safety_elec = False
                    is_safety_power = True
                    is_frame_safety = False
                    self.logger.info("防压导板检测：电气房侧不安全 (没有检测到长导板)")
            
            # 计算集卡停放偏转角度
            if len(all_target_list) >= 2:
                sorted_all_target = sorted(all_target_list, key=lambda x: x[0])
                truck_x, truck_y, truck_angle, img0 = get_center_point(sorted_all_target, img0, center_pos='up')
                cv2.putText(img0, f"truck_angle: {truck_angle:.3f}", (1500, 1350), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), thickness=2)

            # 根据新逻辑计算动力房侧安全状态
            if is_safety_elec:
                ladder_x, ladder_y = 0, 0
                if len(long_target_list) == 1:
                    target_x = (long_target_list[0][0] + long_target_list[0][2])/2
                    target_y = long_target_list[0][1]   # 检测框上边缘中心点
                else:
                    if len(long_target_list) > 1:
                        sorted_long_target = sorted(long_target_list, key=lambda x: x[0])
                        target_x, target_y, _, img0 = get_center_point(sorted_long_target, img0, center_pos='up')
                    else:
                        target_x, target_y = 0, 0
                
                if len(flag_list) == 0 or len(flag_list) > 2:
                    is_safety_power = False
                    is_frame_safety = False
                    self.logger.info("防压导板检测：动力房侧不安全 (梯子检测数量异常)")
                elif len(flag_list) == 1:
                    point1 = (flag_list[0][0], flag_list[0][3])
                    point2 = (flag_list[0][2], flag_list[0][3])
                    cntr_angle = get_angle(point1, point2)
                    ladder_x = (point1[0] + point2[0]) / 2
                    ladder_y = (point1[1] + point2[1]) / 2
                elif len(flag_list) == 2:
                    ladder_x, ladder_y, cntr_angle, img0 = get_center_point(flag_list, img0, center_pos='down')
                
                if ladder_x > 0 and ladder_y > 0:  # 确保有有效的梯子位置
                    cv2.circle(img0, (int(ladder_x), int(ladder_y)), 5, (0, 255, 0), -1)
                    cv2.circle(img0, (int(target_x), int(target_y)), 5, (0, 255, 0), -1)
                    y = target_y - (ladder_y + config_info['pixel_dis'])
                    if y <= config_info['pixel_daoban']:
                        is_safety_power = True
                        self.logger.info(f"防压导板检测：动力房侧安全 (像素距离{y:.1f} <= 阈值{config_info['pixel_daoban']})")
                    else:
                        is_safety_power = False
                        self.logger.info(f"防压导板检测：动力房侧不安全 (像素距离{y:.1f} > 阈值{config_info['pixel_daoban']})")
                    
                    # 计算实际距离
                    actual_dis = 0.01 * 0.476190476 * (target_y - ladder_y)
                    cv2.putText(img0, f"pixel_dis: {y:.3f}", (50, 1350), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), thickness=2)
                    cv2.putText(img0, f"real_dis: {actual_dis:.3f}", (500, 1350), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), thickness=2)
                    cv2.putText(img0, f"cntr_angle: {cntr_angle:.3f}", (1000, 1350), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), thickness=2)

            # 计算角度差
            delta_angle = abs(cntr_angle - truck_angle)
            cv2.putText(img0, f"delta_angle: {delta_angle:.3f}", (2000, 1350), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), thickness=2)
            
            # 角度判断 - 默认安全，角度差超过阈值时才设为不安全
            if delta_angle >= config_info['angle']:
                self.logger.info(f"防压导板检测：角度差不安全 (角度差{delta_angle:.2f}° >= 阈值{config_info['angle']}°)")
            else:
                self.logger.info(f"防压导板检测：角度差安全 (角度差{delta_angle:.2f}° < 阈值{config_info['angle']}°)")
            
            # 根据新逻辑综合判断安全状态
            if is_safety_elec and is_safety_power and delta_angle < config_info['angle']:
                is_frame_safety = True
            else:
                is_frame_safety = False
            
            # 记录当前帧结果
            if is_frame_safety:
                self.fya_daoban_res_history.append(1)
            else:
                self.fya_daoban_res_history.append(0)
            
            # 保持最近10帧的结果
            if len(self.fya_daoban_res_history) > 10:
                self.fya_daoban_res_history.pop(0)
            
            # 连续10帧都安全才认为安全
            if sum(self.fya_daoban_res_history) == 10:
                is_safety = True
                self.logger.info(f"防压导板检测：连续{len(self.fya_daoban_res_history)}帧安全，总体判断为安全")
            else:
                is_safety = False
                self.logger.info(f"防压导板检测：最近{len(self.fya_daoban_res_history)}帧中{sum(self.fya_daoban_res_history)}帧安全，总体判断为不安全")

            # 更新状态变量
            self.fya_daoban_safety_elec = is_safety_elec
            self.fya_daoban_safety_power = is_safety_power
            self.fya_daoban_safety = is_safety

            # 持续输出当前状态
            self.logger.info(f"防压导板检测状态 - 电气房侧:{'安全' if is_safety_elec else '不安全'}, 动力房侧:{'安全' if is_safety_power else '不安全'}, 角度差:{delta_angle:.2f}°, 总体:{'安全' if is_safety else '不安全'}")
            
            # 只在状态变化时输出警告并上报
            if self.fya_daoban_prev_safety != is_safety:
                if is_safety:
                    self.logger.warning("防压导板检测：状态从危险变为安全！")
                else:
                    self.logger.warning("防压导板检测：检测到压导板危险！")
                self.fya_daoban_prev_safety = is_safety
                # 状态变化时立即上报
                self.send_msg()

            # 绘制状态信息
            if is_safety_elec:
                cv2.putText(img0, f"electrical: safe", (1000, 1450), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 0), thickness=2)
            else:
                cv2.putText(img0, f"electrical: unsafe", (1000, 1450), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 0, 255), thickness=2)
            
            if is_safety_power:
                cv2.putText(img0, f"power: safe", (1800, 1450), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 0), thickness=2)
            else:
                cv2.putText(img0, f"power: unsafe", (1800, 1450), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 0, 255), thickness=2)
            
            if is_safety:
                cv2.putText(img0, f"state: safe", (2600, 1450), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 0), thickness=2)
            else:
                cv2.putText(img0, f"state: unsafe", (2600, 1450), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 0, 255), thickness=2)

            # 保存专门的防压导板debug图
            self._debug_fya_daoban_save(img0, obj_lst[0], '38', is_safety, is_safety_elec, is_safety_power, 
                                       delta_angle, long_target_list, flag_list, small_area, big_area, cntr_type)

        except Exception as e:
            self.logger.error(f"防压导板检测错误: {e}")

    def _check_fya_daoban_conditions(self):
        """检查防压导板检测的触发条件，并输出详细状态信息"""
        try:
            # 1. 检查是否有集卡引导任务
            if self.guid_task is None:
                self.logger.info("防压导板检测条件不满足：没有集卡引导任务")
                return False
            
            # 2. 检查是否处于引导状态
            if not self.guid_task.in_guid:
                self.logger.info("防压导板检测条件不满足：不在引导状态")
                return False
            
            # 3. 检查PLC信息是否可用
            if self.plc_info is None:
                self.logger.info("防压导板检测条件不满足：PLC信息不可用")
                return False
            
            # 4. 检查吊具位置和状态
            trolley_pos = self.plc_info.trolley_pos
            hoist_height = self.plc_info.hoist_height
            spreader_lock = self.plc_info.spreader_lock
            hoist_velocity = self.plc_info.hoist_velocity
            
            # 5. 检查是否在车道侧且高度合适
            if trolley_pos >= 3:  # 不在车道侧
                self.logger.info(f"防压导板检测条件不满足：不在车道侧 (trolley_pos={trolley_pos})")
                return False
            
            if hoist_height >= 6:  # 高度太高，不需要检测
                self.logger.info(f"防压导板检测条件不满足：高度太高 (hoist_height={hoist_height:.2f}m)")
                return False
            
            # 6. 检查吊具状态
            if not spreader_lock:  # 吊具没有带箱
                self.logger.info("防压导板检测条件不满足：吊具没有带箱")
                return False
            
            
            # 7. 检查高度是否在检测范围内 - 使用配置中的obj_h参数
            config_info = get_config_C22(True, self.ALGL_CONFIG)  # 假设高箱
            if hoist_height > config_info['obj_h']:
                self.logger.info(f"防压导板检测条件不满足：高度太高 (hoist_height={hoist_height:.2f}m > {config_info['obj_h']}m)")
                return False
            
            # 8. 检查是否为内集卡放箱操作
            if self.guid_task.truck_type.lower() != 'itk':
                self.logger.info(f"防压导板检测条件不满足：不是内集卡 (truck_type={self.guid_task.truck_type})")
                return False
            
            if self.guid_task.pick_or_drop != 2:  # 不是放箱操作
                self.logger.info(f"防压导板检测条件不满足：不是放箱操作 (pick_or_drop={self.guid_task.pick_or_drop})")
                return False
            return True
            
        except Exception as e:
            self.logger.error(f"检查防压导板条件时出错: {e}")
            return False

    def _put_img_in_queue(self, queue, img):
        """清空并放入图像"""
        if queue.full():
            with queue.mutex:
                queue.queue.clear()
        queue.put(img)

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            if frame is None:
                return

            img = self.image_process.rectify_frame(frame.frame, str(camera_id))
            if camera_id == 25:
                self._put_img_in_queue(self.c14_det_queue, img)
            elif camera_id == 26:
                self._put_img_in_queue(self.c15_det_queue, img)
            elif camera_id == 27:
                self._put_img_in_queue(self.c16_det_queue, img)
            elif camera_id == 28:
                self._put_img_in_queue(self.c17_det_queue, img)
            elif camera_id == 13:
                self._put_img_in_queue(self.c2_queue, img)
            elif camera_id == 38:
                self._put_img_in_queue(self.c22_queue, img)
        except Exception as e:
            self.logger.error(f"Failed to process camera{camera_id} message: {traceback.format_exc()}")

    def _camera_callback(self, msg: CameraMsg):
        pass

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        pass

    def _lidar_callback(self, msg: LidarCustomMsg, id: int):
        try:
            # pcd = custom_to_pcd(msg)
            pass
        except Exception as e:
            self.logger.error(f"Failed to save Lidar{msg.lidar_id} message to PCD: {e}")

    def _plc_callback(self, msg: PlcMsg):
        self.plc_info = plc_utils.ros_to_zmq(msg)

    def _sync_callback(self, *msgs):
        pass

    def _rtk_callback(self, msg):
        raise NotImplementedError

    def _laser_callback(self, msg):
        raise NotImplementedError


    def _build_cntr_lock_result(self,) -> RecognizeResult:
        # 创建图片数据列表，支持多相机
        image_data_list = []
        
        # 如果有图片信息，添加到列表中
        if self.container_lock['images']['image']:
            image_data = ImageData()
            image_data.image = self.container_lock['images']['image']
            image_data.datetime = self.container_lock['images']['datetime']
            image_data_list.append(image_data)

        result = RecognizeResult()
        result.item = 'container_lock'
        result.state = self.container_lock['state']
        result.confident = self.container_lock['confident']
        result.result = self.container_lock['result']
        result.images = image_data_list
        return result


    def send_msg(self):
        msg = SideSafetyMsg()
        cntr_lock_result = self._build_cntr_lock_result()
        setattr(msg, 'container_lock', cntr_lock_result)

        msg.anti_truck_lift = self.anti_truck_lift
        if self.anti_truck_board_smash_c2 == 1:
            msg.anti_truck_board_smash = self.anti_truck_board_smash_c2
        elif self.anti_truck_board_smash_c22 == 1:
            msg.anti_truck_board_smash = self.anti_truck_board_smash_c22
        else:
            msg.anti_truck_board_smash = self.anti_truck_board_smash_c2

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"side_safety_detect_{id}"
        msg.header = msg_header
        self.side_safety_publisher.publish(msg)

    def _timer_callback(self):
        pass

def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("side_safety_node")
    side_safety_node = SideSafetyNode()

    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(side_safety_node, freq=0.05, spin_interval=0)  # 降低频率，减少系统负载
        # rclpy.spin(side_safety_node)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"side_safety_node异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        side_safety_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()