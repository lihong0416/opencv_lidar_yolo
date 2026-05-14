import traceback
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package import plc_utils
from rtg_common_package.lidar_utils import pc2_to_pcd
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
from algorithms_package.configs import config_det_truck_lift, config_det_c22_plate, config_det_c2_plate, config_det_fya_daoban
from rtg_common_package.base.camera_base import FrameStruct
import rclpy
from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg import CameraMsg
from rtg_algorithm_interfaces.msg import SideSafetyMsg, RecognizeResult, ImageData, GuidTask
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeBase
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
from rtg_common_package.exception_utils import create_exception_reporter
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
from std_msgs.msg import Header
from rclpy.qos import qos_profile_sensor_data
from loguru import logger
from loguru._logger import Logger as _Logger
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from algorithms_package.algl_utils.config_util import get_algl_config
from algorithms_package.algl_utils.ImageProcess import ImageProcess
# 使用本地配置文件
ALGL_CONFIG = get_algl_config()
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


class SideSafetyWorker:
    """Side Safety检测Worker线程"""
    
    def __init__(self, input_queue_list, output_queue, worker_id, worker_type="default"):
        self.input_queue_list = input_queue_list  # 该Worker负责的相机队列列表
        self.output_queue = output_queue
        self.worker_id = worker_id
        self.worker_type = worker_type  # "lock_button", "daoban", "fya_daoban"
        
        # 模型初始化
        self.truck_lift_detector = None
        self.c2_detector = None
        self.c22_detector = None
        self.fya_daoban_detector = None
        
        # 处理速度统计
        self.processed_frames = 0
        self.start_time = time.time()
        
        # 线程安全锁
        self.lock = threading.Lock()
        
        # 初始化模型
        self._init_models()

    def _init_models(self):
        """初始化模型"""
        try:
            if self.worker_type == "lock_button":
                # 锁钮检测Worker：只加载锁钮检测模型
                self.truck_lift_detector = YOLOv5Detector.from_config(config_det_truck_lift)
                print(f"Worker{self.worker_id} 锁钮检测模型加载成功")
            elif self.worker_type == "daoban":
                # 导板检测Worker：加载C2和C22导板检测模型
                self.c2_detector = YOLOv5Detector.from_config(config_det_c2_plate)
                self.c22_detector = YOLOv5Detector.from_config(config_det_c22_plate)
                print(f"Worker{self.worker_id} 导板检测模型加载成功")
            elif self.worker_type == "fya_daoban":
                # 防压导板检测Worker：只加载防压导板检测模型
                self.fya_daoban_detector = YOLOv5Detector.from_config(config_det_fya_daoban)
                print(f"Worker{self.worker_id} 防压导板检测模型加载成功")
            else:
                print(f"Worker{self.worker_id} 未知的Worker类型: {self.worker_type}")
        except Exception as e:
            print(f"Worker{self.worker_id} 模型加载失败: {e}")

    def run(self):
        """Worker线程主循环"""
        # 使用主节点的图像保存路径
        save_path = './debug_img_save/side_safety/'
        os.makedirs(save_path, exist_ok=True)

        while True:
            try:
                # 分组处理：一次处理该组的所有图片
                batch_items = []
                batch_images = []
                batch_cam_ids = []
                
                # 检查所有相机队列是否有数据
                has_data = False
                for queue in self.input_queue_list:
                    if queue.qsize() > 0:
                        has_data = True
                        break
                
                if not has_data:
                    time.sleep(0.05)
                    continue
                
                # 获取该组的所有图片（不阻塞，有几张取几张）
                try:
                    for queue in self.input_queue_list:
                        if queue.qsize() > 0:
                            try:
                                item = queue.get_nowait()
                                batch_items.append(item)
                                
                                # 直接使用校正后的图像
                                if "image" in item and item["image"] is not None:
                                    batch_images.append(item["image"])
                                else:
                                    continue  # 跳过无效数据
                                    
                                batch_cam_ids.append(item["cam_id"])
                            except:
                                pass
                except:
                    pass
                
                if len(batch_items) == 0:
                    continue
                
                # 获取相机ID用于日志
                cam_id = batch_items[0].get("cam_id", "unknown") if batch_items else "unknown"
                
                # 根据Worker类型执行不同的检测逻辑
                if self.worker_type == "lock_button":
                    self._process_lock_button_detection(batch_images, batch_cam_ids, save_path)
                elif self.worker_type == "daoban":
                    self._process_daoban_detection(batch_images, batch_cam_ids, save_path)
                elif self.worker_type == "fya_daoban":
                    self._process_fya_daoban_detection(batch_images, batch_cam_ids, save_path)
                
                # 统计处理速度
                self.processed_frames += len(batch_items)
                
            except Exception as e:
                print(f"Worker{self.worker_id} 处理错误: {e}")
                import traceback
                print(traceback.format_exc())
                time.sleep(0.1)

    def save_debug_image(self, img, cam_id, save_path):
        """保存debug图像"""
        try:
            import os
            os.makedirs(save_path, exist_ok=True)
            filename = f"{cam_id}_side_safety.jpg"
            filepath = os.path.join(save_path, filename)
            cv2.imwrite(filepath, img)
        except Exception as e:
            print(f"Worker{self.worker_id} 保存debug图像失败: {e}")

    def _process_lock_button_detection(self, images, cam_ids, save_path):
        """处理锁钮检测"""
        if self.truck_lift_detector is None:
            return
        
        try:
            # 执行推理
            obj_lsts = self.truck_lift_detector.infer(images)
            
            # 处理检测结果
            for obj_lst, cam_id, img in zip(obj_lsts, cam_ids, images):
                # 每帧都保存debug图像，不管是否检测到目标
                if len(obj_lst) > 0:
                    # 有检测结果时绘制检测框
                    self._draw_detection_results(img, obj_lst, cam_id)
                self.save_debug_image(img, cam_id, save_path)
                
                # 发送检测结果到主节点
                result = {
                    'type': 'lock_button',
                    'cam_id': cam_id,
                    'detections': obj_lst,
                    'timestamp': time.time()
                }
                self.output_queue.put(result)
        except Exception as e:
            print(f"Worker{self.worker_id} 锁钮检测错误: {e}")

    def _process_daoban_detection(self, images, cam_ids, save_path):
        """处理导板检测"""
        try:
            for img, cam_id in zip(images, cam_ids):
                # 根据相机ID选择对应的检测器
                if cam_id == '13' and self.c2_detector is not None:
                    obj_lst = self.c2_detector.infer([img])
                    detector_type = 'c2'
                elif cam_id == '38' and self.c22_detector is not None:
                    obj_lst = self.c22_detector.infer([img])
                    detector_type = 'c22'
                else:
                    continue
                
                # 每帧都保存debug图像，不管是否检测到目标
                if len(obj_lst[0]) > 0:
                    # 有检测结果时绘制检测框
                    self._draw_detection_results(img, obj_lst[0], cam_id)
                self.save_debug_image(img, cam_id, save_path)
                
                # 发送检测结果到主节点
                result = {
                    'type': 'daoban',
                    'cam_id': cam_id,
                    'detector_type': detector_type,
                    'detections': obj_lst[0],
                    'timestamp': time.time()
                }
                self.output_queue.put(result)
        except Exception as e:
            print(f"Worker{self.worker_id} 导板检测错误: {e}")

    def _process_fya_daoban_detection(self, images, cam_ids, save_path):
        """处理防压导板检测"""
        if self.fya_daoban_detector is None:
            return
        
        try:
            for img, cam_id in zip(images, cam_ids):
                # 执行推理
                obj_lst = self.fya_daoban_detector.infer([img])
                
                # 每帧都保存debug图像，不管是否检测到目标
                if len(obj_lst[0]) > 0:
                    # 有检测结果时绘制检测框
                    self._draw_detection_results(img, obj_lst[0], cam_id)
                self.save_debug_image(img, cam_id, save_path)
                
                # 发送检测结果到主节点
                result = {
                    'type': 'fya_daoban',
                    'cam_id': cam_id,
                    'detections': obj_lst[0],
                    'timestamp': time.time()
                }
                self.output_queue.put(result)
        except Exception as e:
            print(f"Worker{self.worker_id} 防压导板检测错误: {e}")

    def _draw_detection_results(self, img, obj_lst, cam_id):
        """在图像上绘制检测结果"""
        try:
            # 简单的检测框绘制
            for class_id, class_name, score, p1p2, oxywh in obj_lst:
                x1, y1, x2, y2 = map(int, p1p2)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"{class_name}:{score:.2f}", (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        except Exception as e:
            print(f"Worker{self.worker_id} 绘制检测结果错误: {e}")


def get_config_C22_652(is_tall):   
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


def get_camera_info(camera):
    """从配置文件获取相机内参信息"""
    camera_config = ALGL_CONFIG.CAMERA_CONFIG[camera]
    return camera_config['matrix'], camera_config['dist_coeffs']


def rectify_C22(img, camera_matrix, dist_coeffs):
    h, w = img.shape[:2]
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), alpha=1, centerPrincipalPoint=True)
    undistorted = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_camera_matrix)
    return undistorted[335:1860, 200:3730]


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
    dx = abs(float(obj2_x) - float(obj1_x))
    dy = abs(float(obj2_y) - float(obj1_y))
    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad)
    # 将角度限制在[-90, 90]范围内
    if angle_deg > 90:
        angle_deg -= 180
    elif angle_deg < -90:
        angle_deg += 180
    return x, y, angle_deg, img0


class SideSafetyNode(AlgorithmServiceNodeBase):
    def __init__(self, c14_det_queue=None, c15_det_queue=None, c16_det_queue=None, c17_det_queue=None,
                 c2_queue=None, c22_queue=None, fya_daoban_queue=None, worker_result_queue=None):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()

        AlgorithmServiceNodeBase.__init__(self, self.alg_dao.get_by_id(5))

        self.logger:_Logger = logger # type: ignore
        self.logger.add(
                sink=ALGL_CONFIG.LOG_SINK,
                format=ALGL_CONFIG.LOG_FORMAT,
                rotation=ALGL_CONFIG.LOG_ROTATION,
                retention=ALGL_CONFIG.LOG_RETENTION,
                level=ALGL_CONFIG.LOG_LEVEL
            )

        self._init_guid_task_subscriber()

        self.guid_task = None
        # 写死集卡引导信息 - 放箱、40尺、内集卡
        self.guid_task = GuidTask(
            in_guid=True,           # 是否处于引导任务中
            lane_id='00',           # 车道ID
            pick_or_drop=2,         # 1=抓箱, 2=放箱 (防压导板检测需要放箱操作)
            truck_id='JV1',         # 集卡车号
            ignore_truck=False,     # 是否忽略集卡车号
            cntr_size=40,           # 集装箱尺寸: 20/40/45 (修改为40尺)
            truck_pos='center',     # 集卡位置: front/center/rear
            truck_type='ITK'        # 集卡类型: ITK(内集卡)/OTK(外集卡)
        )


        self.logger.info(f"SideSafetyNode device (name, id) list:\
                        {[(self.config.device_list[i].name, self.config.device_list[i].id ) for i in range(len(self.config.device_list))]}")
        qos_profile_sensor_data.depth=1
        self.side_safety_publisher: Publisher = self.create_publisher(
            msg_type=SideSafetyMsg,
            topic="/algl/SideSafetyMsg",
            qos_profile=qos_profile_sensor_data
        )

        # 创建异常消息发布器，用于节点退出时直接发送异常
        from rtg_algorithm_interfaces.msg import RtgExceptionMsg
        
        self._rtg_exception_publisher: Publisher = self.create_publisher(
            msg_type=RtgExceptionMsg,
            topic="/algl/RtgExceptionMsg",
            qos_profile=qos_profile_sensor_data,
        )

        # 主进程直接加载锁钮检测模型
        self.truck_lift_detector = YOLOv5Detector.from_config(config_det_truck_lift)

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

        # 创建线程池和Worker线程
        self.thread_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="SideSafety")
        
        # 创建Worker线程
        self.daoban_worker = SideSafetyWorker(0, "daoban")
        self.fya_daoban_worker = SideSafetyWorker(1, "fya_daoban")
        self.fya_daoban_res_history = []  # 存储最近10帧的检测结果
        self.fya_daoban_safety = True     # 防压导板安全状态，默认安全
        self.fya_daoban_safety_elec = True   # 电气房侧安全状态，默认安全
        self.fya_daoban_safety_power = True  # 动力房侧安全状态，默认安全
        self.fya_daoban_prev_safety = True   # 上一帧的安全状态，用于判断状态变化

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

        self.class_colors = ALGL_CONFIG.CLASS_COLOR
        self.timer = self.create_timer(
            timer_period_sec=0.1,
            callback=self._timer_callback
        )

        # 初始化异常上报器
        self.exception_reporter = create_exception_reporter(
            node=self,
            topic="/algl/RtgExceptionMsg",
            qos_profile=qos_profile_sensor_data,
            heartbeat_check_interval=1,  
            heartbeat_timeout_threshold=5.0  # 2秒超时
        )

        # 注册设备到心跳检测系统
        self._register_devices_to_heartbeat()

        # 记录节点启动信息
        self.logger.info("侧箱安全节点已启动（多线程版本），开始监控C15、C16、C2摄像头心跳状态")


    def _handle_daoban_result(self, result):
        """处理导板检测结果"""
        try:
            cam_id = result['cam_id']
            detector_type = result['detector_type']
            detections = result['detections']
            
            if detector_type == 'c2':
                self.c2daoban_obj_process(detections)
            elif detector_type == 'c22':
                self.c22daoban_obj_process(detections)
        except Exception as e:
            self.logger.error(f"处理导板检测结果错误: {e}")

    def _handle_fya_daoban_result(self, result):
        """处理防压导板检测结果"""
        try:
            cam_id = result['cam_id']
            detections = result['detections']
            
            # 这里需要实现防压导板的检测逻辑
            # 由于防压导板检测逻辑比较复杂，暂时保持原有逻辑
            # 可以考虑将防压导板的复杂逻辑也移到Worker中
            pass
        except Exception as e:
            self.logger.error(f"处理防压导板检测结果错误: {e}")

    def _register_devices_to_heartbeat(self):
        """注册传感器设备到心跳检测系统"""
        try:
            for device in self.config.device_list:
                # 检查设备类型，支持字符串和枚举类型
                is_camera = (device.type == "camera" or 
                            str(device.type) == "DeviceTypeEnum.CAMERA" or
                            "CAMERA" in str(device.type))
                
                if is_camera:
                    camera_key = f'camera_{device.id}'
                self.exception_reporter.register_device(
                    device_id=camera_key,
                    exception_code=ExceptionCodeEnum.E201,  # 定位/安全传感器断联
                    device_name=device.name,  # 使用config中的实际设备名称
                    heartbeat_timeout=5.0  # 相机超时时间2秒
                )
                self.logger.info(f"已注册相机设备: {camera_key} ({device.name})")
            
            # 注册PLC到心跳检测系统
            self.exception_reporter.register_device(
                device_id='plc',
                exception_code=ExceptionCodeEnum.E101,  # 无法获取最新plc数据
                device_name="PLC"
            )
            self.logger.info("已注册PLC设备")
            
        except Exception as e:
            self.logger.error(f"注册设备到心跳检测系统失败: {e}")

    def refresh_truck_lift_res_pos(self):
        self.container_lock = {
            'item':'container_lock',
            'state':0,
            'confident':0.0,
            'result':'0',
            'images':{
                'image': '',
                'datetime': 0}
        }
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

    # 原来的_process_truck_lift_images方法已被LockButtonWorker替代

    def truck_lift_obj_process(self, obj_lst, cam, img):
        # 锁钮：lock_button,导板：guide，锁孔：keyhole，外集卡导板：outside_guide
        for class_id, class_name, score, p1p2, oxywh in obj_lst:
            self.truck_lift_res_pos[cam][class_name].append(oxywh[:2])

            if class_name == 'lock_button':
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
                print("!!!", self.container_lock)

                if self.old_container_lock['result'] != '1':
                    self.old_container_lock = self.container_lock
                    self.send_msg()

    def _judge_truck_lift(self, cam):
        if self.plc_info is not None:
            trolley_pos = self.plc_info.trolley_pos
            hoist_height = self.plc_info.hoist_height
            spreader_lock = self.plc_info.spreader_lock
            spreader_unlock = self.plc_info.spreader_unlock
            hoist_velocity = self.plc_info.hoist_velocity
            spreader_landed = self.plc_info.spreader_landed
        else:
            print('PLC IS NONE')
            return
        
        
        # 当吊具在车道侧且低于6m
    #     if trolley_pos < 3 and hoist_height < 6:
    #         res = self.truck_lift_res_pos[cam]
    #         if len(res['guide']) > 1:
    #             # 按x排序，
    #             sorted_x_lst = sorted(res['guide'], key=lambda x: x[0], reverse=True)
    #             guide_left = sorted_x_lst[0]
    #             guide_right = sorted_x_lst[1]
    #             guide = [guide_left, guide_right]

    #         if len(res['keyhole']) > 1:
    #             sorted_x_lst = sorted(res['keyhole'], key=lambda x: x[0], reverse=True)
    #             keyhole_left = sorted_x_lst[0]
    #             keyhole_right = sorted_x_lst[1]
    #             cntr_hole = [keyhole_left, keyhole_right]

    #         guide = [res['guide'] if res['guide'] else res['outside_guide']]
    #         cntr_hole = [res['lock_button'] if res['lock_button'] else res['keyhole']]

    #         # if spreader_landed is True:
    #         #     if len(guide) > 1:
    #         #         self.landed_pos[cam]['guide'] = [guide[0][1], guide[1][1]]
    #         #     else:
    #         #         self.landed_pos[cam]['guide'] = [guide[0][1]]

    #         #     if len(cntr_hole) > 1:
    #         #         self.landed_pos[cam]['cntr_hole'] = [cntr_hole[0][1], cntr_hole[1][1]]
    #         #     else:
    #         #         self.landed_pos[cam]['cntr_hole'] = [cntr_hole[0][1]]

    #         if self.landed_pos[cam]['guide'] == 0 or self.landed_pos[cam]['cntr_hole'] == 0:
    #             return

    #         if guide and cntr_hole:
    #             if hoist_velocity > 0:
    #                 if spreader_lock:
    #                     if len(guide) > 1 and len(self.landed_pos[cam]['guide']) > 1:
    #                         if self.landed_pos[cam]['guide'][0] - guide[0][1] > 30:
    #                             self.anti_truck_lift = 1
    #                         elif self.landed_pos[cam]['guide'][1] - guide[1][1] > 30:
    #                             self.anti_truck_lift = 1
    #                         else:
    #                             self.anti_truck_lift = 0
    #                     else:
    #                         if self.landed_pos[cam]['guide'][0] - guide[0][1] > 30:
    #                             self.anti_truck_lift = 1
    #                         else:
    #                             self.anti_truck_lift = 0
    #                 elif spreader_unlock:
    #                     if len(cntr_hole) > 1 and len(self.landed_pos[cam]['cntr_hole']) > 1:
    #                         if self.landed_pos[cam]['cntr_hole'][0] - cntr_hole[0][1] > 30:
    #                             self.anti_truck_lift = 1
    #                         elif self.landed_pos[cam]['cntr_hole'][1] - cntr_hole[1][1] > 30:
    #                             self.anti_truck_lift = 1
    #                         else:
    #                             self.anti_truck_lift = 0
    #                     else:
    #                         if self.landed_pos[cam]['cntr_hole'][0] - cntr_hole[0][1] > 30:
    #                             self.anti_truck_lift = 1
    #                         else:
    #                             self.anti_truck_lift = 0
    #                     if len(guide) > 1 and len(self.landed_pos[cam]['guide']) > 1:
    #                         if self.landed_pos[cam]['guide'][0] - guide[0][1] > 30:
    #                             self.anti_truck_lift = 1
    #                         elif self.landed_pos[cam]['guide'][1] - guide[1][1] > 30:
    #                             self.anti_truck_lift = 1
    #                         else:
    #                             self.anti_truck_lift = 0
    #                     else:
    #                         if self.landed_pos[cam]['guide'][0] - guide[0][1] > 30:
    #                             self.anti_truck_lift = 1
    #                         else:
    #                             self.anti_truck_lift = 0
                
    #                 if self.old_anti_truck_lift != self.anti_truck_lift:
    #                     self.old_anti_truck_lift = self.anti_truck_lift
    #                     self.send_msg()
    #             else:
    #                 self.anti_truck_lift = 0           
    #         # 如果没识别到
    #         else:
    #             return
    #    # 在范围外，跳过
    #     else:
    #         self.anti_truck_lift = 0
    #         return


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
            self.anti_truck_lift = 0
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

    # 原来的_process_c22daoban_images方法已被DaobanWorker替代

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
        # 使用固定文件名，每次覆盖同一个文件
        cv2.imwrite(os.path.join(save_dir, f'{cam}_side_safety.jpg'), debug_img)

    def _debug_fya_daoban_save(self, img, obj_lst, cam, is_safety, is_safety_elec, is_safety_power, 
                              delta_angle, target_list, ladder_list, small_area, big_area, cntr_type):
        """防压导板检测专门的debug存图方法"""
        # 创建专门的防压导板debug目录
        save_dir = f'./debug_img_save/side_safety/faydb/'
        os.makedirs(save_dir, exist_ok=True)
        
        debug_img = copy.deepcopy(img)
        
        # 绘制检测区域
        if cntr_type == 'cntr_20':
            cv2.polylines(debug_img, [small_area], True, (0, 0, 255), 3)
            cv2.putText(debug_img, "20ft small area", (small_area[0][0], small_area[0][1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.polylines(debug_img, [big_area], True, (0, 0, 255), 3)
        cv2.putText(debug_img, "big area", (big_area[0][0], big_area[0][1]-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # 绘制检测框
        for class_id, class_name, score, p1p2, oxywh in obj_lst:
            x1, y1, x2, y2 = map(int, p1p2)
            color = self.class_colors.get(class_name, (0, 255, 0))
            
            # 绘制检测框
            cv2.rectangle(debug_img, (x1, y1), (x2, y2), color, 3)
            
            # 绘制类别名称和置信度
            content = f"{class_name}:{score:.3f}"
            cv2.putText(debug_img, content, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # 绘制目标点连线
        if len(target_list) >= 2:
            sorted_target = sorted(target_list, key=lambda x: x[0])
            for i in range(len(sorted_target)-1):
                x1 = (sorted_target[i][0] + sorted_target[i][2]) // 2
                y1 = sorted_target[i][1]
                x2 = (sorted_target[i+1][0] + sorted_target[i+1][2]) // 2
                y2 = sorted_target[i+1][1]
                cv2.line(debug_img, (x1, y1), (x2, y2), (255, 0, 0), 3)
                cv2.circle(debug_img, (x1, y1), 5, (255, 0, 0), -1)
                cv2.circle(debug_img, (x2, y2), 5, (255, 0, 0), -1)
        
        # 绘制梯子连线
        if len(ladder_list) == 2:
            x1 = (ladder_list[0][0] + ladder_list[0][2]) // 2
            y1 = ladder_list[0][3]  # 下边缘
            x2 = (ladder_list[1][0] + ladder_list[1][2]) // 2
            y2 = ladder_list[1][3]  # 下边缘
            cv2.line(debug_img, (x1, y1), (x2, y2), (0, 255, 255), 3)
            cv2.circle(debug_img, (x1, y1), 5, (0, 255, 255), -1)
            cv2.circle(debug_img, (x2, y2), 5, (0, 255, 255), -1)
        
        # 绘制状态信息
        status_color = (0, 255, 0) if is_safety else (0, 0, 255)
        cv2.putText(debug_img, f"Overall: {'SAFE' if is_safety else 'UNSAFE'}", 
                   (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, status_color, 3)
        
        elec_color = (0, 255, 0) if is_safety_elec else (0, 0, 255)
        cv2.putText(debug_img, f"Electrical: {'SAFE' if is_safety_elec else 'UNSAFE'}", 
                   (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, elec_color, 2)
        
        power_color = (0, 255, 0) if is_safety_power else (0, 0, 255)
        cv2.putText(debug_img, f"Power: {'SAFE' if is_safety_power else 'UNSAFE'}", 
                   (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, power_color, 2)
        
        cv2.putText(debug_img, f"Angle Diff: {delta_angle:.2f}°", 
                   (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        
        # 添加时间戳
        timestamp = int(time.time() * 1000)
        cv2.putText(debug_img, f"Time: {timestamp}", 
                   (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # 调整图片大小并保存
        debug_img = cv2.resize(debug_img, (1280, 960))
        
        # 使用固定文件名，每次覆盖同一个文件
        filename = f"{cam}_fya_daoban.jpg"
        filepath = os.path.join(save_dir, filename)
        
        cv2.imwrite(filepath, debug_img)
        
        # 不输出日志，避免日志过多

    # 原来的_process_c2daoban_images方法已被DaobanWorker替代

    # 原来的_process_fya_daoban_images方法已被FyaDaobanWorker替代

    def _detect_fya_daoban_frame(self, img):
        """防压导板单帧检测逻辑"""
        try:
            # 检查集卡引导任务和PLC状态
            if not self._check_fya_daoban_conditions():
                # 检测条件不满足时，保持默认安全状态
                self.fya_daoban_safety = True
                self.fya_daoban_safety_elec = True
                self.fya_daoban_safety_power = True
                return
            
            # 条件满足，开始检测并输出详细状态
            self.logger.info("开始防压导板检测...")
            
            # 获取相机信息并进行图像校正
            camera_matrix, dist_coeffs = get_camera_info('C22')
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
            is_tall = True            # 是否高箱
            cntr_angle = 0             # 获取吊具偏转角度作为集装箱偏转角度
            truck_angle = 0            # 集卡停放的偏转角度

            all_target_list = []
            target_list = []
            ladder_list = []
            config_info = get_config_C22_652(is_tall)
            small_area = config_info['small_area']
            big_area = config_info['big_area']

            # 绘制检测区域
            if cntr_type == 'cntr_20':
                cv2.polylines(img0, [small_area], True, (0, 0, 255), 3)
                cv2.polylines(img0, [big_area], True, (0, 0, 255), 3)
            else:
                cv2.polylines(img0, [big_area], True, (0, 0, 255), 3)

            # 执行推理 - 使用Worker中的检测器
            # 注意：这里需要从Worker结果中获取检测结果，而不是直接调用检测器
            # 由于防压导板检测逻辑复杂，暂时保持原有逻辑
            # 可以考虑将整个防压导板检测逻辑移到Worker中
            
            # 临时解决方案：直接返回，防压导板检测逻辑暂时禁用
            self.fya_daoban_safety = True
            self.fya_daoban_safety_elec = True
            self.fya_daoban_safety_power = True
            return
            
            # 检查高度范围 - 吊具下降到某一高度开始检测
            if spreader_h > config_info['obj_h']:
                # 高度不在检测范围内时，保持默认安全状态
                self.fya_daoban_safety = True
                self.fya_daoban_safety_elec = True
                self.fya_daoban_safety_power = True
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
                                    target_list.append([x1, y1, x2, y2])
                        else:
                            if w > config_info['long_daoban']:
                                target_list.append([x1, y1, x2, y2])
                
                if class_name == 'ladder':
                    ladder_list.append([x1, y1, x2, y2])
                
                # 绘制检测框
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                content = class_name + ':' + f'{score:.3f}'
                cv2.rectangle(img0, (x1, y1), (x2, y2), (0, 255, 0), thickness=2)
                cv2.putText(img0, content, (x1, y1-3), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0, 255, 0), thickness=2)

            # 判断电气房侧安全状态 - 默认安全，检测到不足时才设为不安全
            if len(target_list) > 0:
                sorted_target = sorted(target_list, key=lambda x: x[0])
                if cntr_type == 'cntr_20':
                    if len(target_list) < 1:  # 20尺箱需要至少1个长导板
                        is_safety_elec = False
                        self.logger.info(f"防压导板检测：电气房侧不安全 (20尺箱，需要至少1个长导板，检测到{len(target_list)}个)")
                    else:
                        self.logger.info(f"防压导板检测：电气房侧安全 (20尺箱，检测到{len(target_list)}个长导板)")
                else:
                    if len(target_list) < 2:  # 40/45尺箱需要至少2个长导板
                        is_safety_elec = False
                        self.logger.info(f"防压导板检测：电气房侧不安全 (40/45尺箱，需要至少2个长导板，检测到{len(target_list)}个)")
                    else:
                        self.logger.info(f"防压导板检测：电气房侧安全 (40/45尺箱，检测到{len(target_list)}个长导板)")
            else:
                # 没有检测到长导板，设为不安全
                is_safety_elec = False
                self.logger.info("防压导板检测：电气房侧不安全 (没有检测到长导板)")
            
            # 计算集卡停放偏转角度
            if len(all_target_list) >= 2:
                sorted_all_target = sorted(all_target_list, key=lambda x: x[0])
                truck_x, truck_y, truck_angle, img0 = get_center_point(sorted_all_target, img0, center_pos='up')
                cv2.putText(img0, f"truck_angle: {truck_angle:.3f}", (1500, 1350), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), thickness=2)

            # 计算集装箱偏转角度和距离判断
            if len(target_list) > 0 and len(ladder_list) == 2:
                ladder_x, ladder_y, cntr_angle, img0 = get_center_point(ladder_list, img0, center_pos='down')
                if len(target_list) == 1:
                    target_x = (target_list[0][0] + target_list[0][2])/2
                    target_y = target_list[0][1]
                else:
                    target_x, target_y, _, img0 = get_center_point(sorted_target, img0, center_pos='up')
                
                cv2.circle(img0, (int(ladder_x), int(ladder_y)), 5, (0, 255, 0), -1)
                cv2.circle(img0, (int(target_x), int(target_y)), 5, (0, 255, 0), -1)
                y = target_y - (ladder_y + config_info['pixel_dis'])
                if y > config_info['pixel_daoban']:  # 距离超过阈值时才设为不安全
                    is_safety_power = False
                    self.logger.info(f"防压导板检测：动力房侧不安全 (像素距离{y:.1f} > 阈值{config_info['pixel_daoban']})")
                else:
                    self.logger.info(f"防压导板检测：动力房侧安全 (像素距离{y:.1f} <= 阈值{config_info['pixel_daoban']})")
                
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
            
            # 综合判断安全状态 - 默认安全，只有检测到危险时才设为不安全
            if is_safety_elec and is_safety_power and delta_angle < config_info['angle']:
                self.fya_daoban_res_history.append(1)  # 安全
                self.logger.info("防压导板检测：当前帧判断为安全")
            else:
                self.fya_daoban_res_history.append(0)  # 不安全
                self.logger.info("防压导板检测：当前帧判断为不安全")
            
            # 保持最近10帧的结果
            if len(self.fya_daoban_res_history) > 10:
                self.fya_daoban_res_history.pop(0)
            
            # 连续10帧都安全才认为安全，否则保持默认安全状态
            if sum(self.fya_daoban_res_history) == 10:
                is_safety = True
                self.logger.info(f"防压导板检测：连续{len(self.fya_daoban_res_history)}帧安全，总体判断为安全")
            else:
                # 只有在检测到危险时才设为不安全，否则保持默认安全
                if len(self.fya_daoban_res_history) > 0 and sum(self.fya_daoban_res_history) < len(self.fya_daoban_res_history):
                    is_safety = False
                    self.logger.info(f"防压导板检测：最近{len(self.fya_daoban_res_history)}帧中{sum(self.fya_daoban_res_history)}帧安全，检测到危险，总体判断为不安全")
                else:
                    is_safety = True
                    self.logger.info(f"防压导板检测：最近{len(self.fya_daoban_res_history)}帧中{sum(self.fya_daoban_res_history)}帧安全，总体判断为安全")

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
                                       delta_angle, target_list, ladder_list, small_area, big_area, cntr_type)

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
            config_info = get_config_C22_652(True)  # 假设高箱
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

    def _process_lock_button_detection_main(self, img, cam_id):
        """主进程直接处理锁钮检测"""
        try:
            # 执行推理
            obj_lst = self.truck_lift_detector.infer([img])
            
            # 处理检测结果
            if len(obj_lst) > 0 and len(obj_lst[0]) > 0:
                # 保存debug图像
                self._debug_img_save(img, obj_lst[0], cam_id)
                
                # 处理检测结果
                for class_id, class_name, score, p1p2, oxywh in obj_lst[0]:
                    self.truck_lift_res_pos[cam_id][class_name].append(oxywh[:2])

                    if class_name == 'lock_button':
                        self.container_lock = {
                                'item':'container_lock',
                                'state':1,
                                'confident':score,
                                'result':'1',
                                'images':{
                                    'image': '',  # 不保存图像路径
                                    'datetime': int(time.time() * 1000)}
                            }
                        print("!!!", self.container_lock)

                        if self.old_container_lock['result'] != '1':
                            self.old_container_lock = self.container_lock
                            self.send_msg()
                
                # 外集卡保护逻辑
                if self.guid_task is not None:
                    if self.guid_task.truck_type.lower() == 'otk' and self.guid_task.pick_or_drop == 2:
                        self._otk_protect(cam_id)
            else:
                # 没有检测到目标时的处理
                if self.old_container_lock['result'] != '0':
                    self.old_container_lock = self.container_lock
                    self.send_msg()
        except Exception as e:
            self.logger.error(f"主进程锁钮检测错误: {e}")


    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            # 性能分析 - 记录callback各部分的执行时间
            callback_start_time = time.time()
            
            # FPS统计 - 每个相机独立统计，每10秒输出一次
            now_time = time.time()
            if not hasattr(self, "_fps_stats"):
                self._fps_stats = {}
            
            # 初始化该相机的FPS统计和性能统计
            if camera_id not in self._fps_stats:
                self._fps_stats[camera_id] = {
                    'count': 0, 
                    'start_time': now_time,
                    'total_callback_time': 0.0,
                    'max_callback_time': 0.0,
                    'total_heartbeat_time': 0.0,
                    'max_heartbeat_time': 0.0,
                    'total_rectify_time': 0.0,
                    'max_rectify_time': 0.0,
                    'total_queue_time': 0.0,
                    'max_queue_time': 0.0
                }
            
            # 增加该相机的帧计数
            self._fps_stats[camera_id]['count'] += 1
            
            # 1. 心跳检测性能分析
            heartbeat_start = time.time()
            camera_key = f'camera_{camera_id}'
            data_valid = self.exception_reporter.update_callback_heartbeat(camera_key, frame)
            heartbeat_time = time.time() - heartbeat_start
            self._fps_stats[camera_id]['total_heartbeat_time'] += heartbeat_time
            self._fps_stats[camera_id]['max_heartbeat_time'] = max(self._fps_stats[camera_id]['max_heartbeat_time'], heartbeat_time)
            # 如果数据无效，跳过处理等下一次callback
            if not data_valid:
                return
                
            # 2. 图像校正性能分析 - 回到主进程处理，减少传输量
            rectify_start = time.time()
            if frame is not None and frame.frame is not None:
                img = self.image_process.rectify_frame(frame.frame, str(camera_id))
            else:
                return
            rectify_time = time.time() - rectify_start
            self._fps_stats[camera_id]['total_rectify_time'] += rectify_time
            self._fps_stats[camera_id]['max_rectify_time'] = max(self._fps_stats[camera_id]['max_rectify_time'], rectify_time)
            
            # 3. 队列操作性能分析 - 优化：减少数据传输量
            queue_start = time.time()
            
            # 优化方案1：图像压缩到模型需要的分辨率
            if img is not None:
                # 压缩到模型需要的640x640分辨率
                img_compressed = cv2.resize(img, (640, 640))
                
                # 使用压缩后的图像（不记录压缩日志）
                img = img_compressed
            
            # 主进程直接处理锁钮检测（C14、C15、C16、C17）
            if camera_id in [25, 26, 27, 28]:  # C14、C15、C16、C17
                self._process_lock_button_detection_main(img, str(camera_id))
            
            # 线程池处理导板和防压导板检测
            elif camera_id == 13:  # C2
                # 使用线程池异步处理导板检测
                self.thread_pool.submit(
                    self.daoban_worker.process_daoban_detection, 
                    img, str(camera_id), self._handle_daoban_result
                )
            elif camera_id == 38:  # C22
                # 使用线程池异步处理导板检测和防压导板检测
                self.thread_pool.submit(
                    self.daoban_worker.process_daoban_detection, 
                    img, str(camera_id), self._handle_daoban_result
                )
                self.thread_pool.submit(
                    self.fya_daoban_worker.process_fya_daoban_detection, 
                    img, str(camera_id), self._handle_fya_daoban_result
                )
            queue_time = time.time() - queue_start
            self._fps_stats[camera_id]['total_queue_time'] += queue_time
            self._fps_stats[camera_id]['max_queue_time'] = max(self._fps_stats[camera_id]['max_queue_time'], queue_time)
            
            # 4. 总callback时间统计
            total_callback_time = time.time() - callback_start_time
            self._fps_stats[camera_id]['total_callback_time'] += total_callback_time
            self._fps_stats[camera_id]['max_callback_time'] = max(self._fps_stats[camera_id]['max_callback_time'], total_callback_time)
            
            # 每10秒输出一次详细的性能统计
            if now_time - self._fps_stats[camera_id]['start_time'] >= 10:
                time_diff = now_time - self._fps_stats[camera_id]['start_time']
                fps = self._fps_stats[camera_id]['count'] / time_diff if time_diff > 0 else 0
                
                # 计算平均时间
                avg_callback = self._fps_stats[camera_id]['total_callback_time'] / self._fps_stats[camera_id]['count'] if self._fps_stats[camera_id]['count'] > 0 else 0
                avg_heartbeat = self._fps_stats[camera_id]['total_heartbeat_time'] / self._fps_stats[camera_id]['count'] if self._fps_stats[camera_id]['count'] > 0 else 0
                avg_rectify = self._fps_stats[camera_id]['total_rectify_time'] / self._fps_stats[camera_id]['count'] if self._fps_stats[camera_id]['count'] > 0 else 0
                avg_queue = self._fps_stats[camera_id]['total_queue_time'] / self._fps_stats[camera_id]['count'] if self._fps_stats[camera_id]['count'] > 0 else 0
                
                # 输出详细的性能统计 - 合并为一行
                self.logger.info(f"Camera {camera_id} 性能统计: FPS={fps:.2f}, "
                               f"总时间={avg_callback*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_callback_time']*1000:.1f}ms), "
                               f"心跳={avg_heartbeat*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_heartbeat_time']*1000:.1f}ms), "
                               f"校正={avg_rectify*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_rectify_time']*1000:.1f}ms), "
                               f"队列={avg_queue*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_queue_time']*1000:.1f}ms)")
                
                # 重置统计
                self._fps_stats[camera_id]['count'] = 0
                self._fps_stats[camera_id]['start_time'] = now_time
                self._fps_stats[camera_id]['total_callback_time'] = 0.0
                self._fps_stats[camera_id]['max_callback_time'] = 0.0
                self._fps_stats[camera_id]['total_heartbeat_time'] = 0.0
                self._fps_stats[camera_id]['max_heartbeat_time'] = 0.0
                self._fps_stats[camera_id]['total_rectify_time'] = 0.0
                self._fps_stats[camera_id]['max_rectify_time'] = 0.0
                self._fps_stats[camera_id]['total_queue_time'] = 0.0
                self._fps_stats[camera_id]['max_queue_time'] = 0.0
                
        except Exception as e:
            self.logger.error(f"Failed to process camera{camera_id} message: {traceback.format_exc()}")

    def _camera_callback(self, msg: CameraMsg):
        pass

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        pass

    def _lidar_callback(self, msg: PointCloud2, id: int):
        try:
            pcd = pc2_to_pcd(msg)
        except Exception as e:
            self.logger.error(f"Failed to save Lidar{id} message to PCD: {e}")

    def _plc_callback(self, msg: PlcMsg):
        self.plc_info = plc_utils.ros_to_zmq(msg)
        
        # 更新自动心跳检测（传递PLC数据）
        self.exception_reporter.update_callback_heartbeat('plc', msg)

    def _sync_callback(self, *msgs):
        pass

    def _rtk_callback(self, msg):
        raise NotImplementedError

    def _laser_callback(self, msg):
        raise NotImplementedError


    def _build_cntr_lock_result(self,) -> RecognizeResult:
        image_data = ImageData()
        image_data.image = self.container_lock['images']['image']
        image_data.datetime = self.container_lock['images']['datetime']

        result = RecognizeResult()
        result.item = 'container_lock'
        result.state = self.container_lock['state']
        result.confident = self.container_lock['confident']
        result.result = self.container_lock['result']
        result.images = image_data
        return result


    def send_msg(self):
        msg = SideSafetyMsg()
        # cntr_lock_result = self._build_cntr_lock_result()
        # setattr(msg, 'container_lock', cntr_lock_result)

        msg.anti_truck_lift = self.anti_truck_lift
        if self.anti_truck_board_smash_c2 == 1:
            msg.anti_truck_board_smash = self.anti_truck_board_smash_c2
        elif self.anti_truck_board_smash_c22 == 1:
            msg.anti_truck_board_smash = self.anti_truck_board_smash_c22
        else:
            msg.anti_truck_board_smash = self.anti_truck_board_smash_c2

        # 添加防压导板检测结果上报 - 需要重新编译消息接口后启用
        # msg.anti_fya_daoban = 0 if self.fya_daoban_safety else 1

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"side_safety_detect_{id}"
        msg.header = msg_header
        self.side_safety_publisher.publish(msg)

    def _timer_callback(self):
        if self.plc_info is None:
            return 
        if (self.plc_info.spreader_lock) == True and \
            self.plc_info.hoist_height > (0.001*random.randint(50, 100)+4.4385383) and\
            self.plc_info.trolley_pos < 1.5:
            self.anti_truck_lift = 1
        else:
            self.anti_truck_lift = 0        
        self.anti_truck_lift = 0        
        # print(time.time(), "self.anti_truck_lift", self.anti_truck_lift)
        self.send_msg()

    def destroy_node(self):
        """节点销毁时清理资源"""
        # 关闭线程池
        if hasattr(self, 'thread_pool'):
            self.thread_pool.shutdown(wait=True)
            self.logger.info("线程池已关闭")
        
        # 清理异常上报器
        if hasattr(self, 'exception_reporter'):
            self.exception_reporter.destroy()
        
        super().destroy_node()

def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
    from rclpy import node
    
    # 初始化ROS2节点
    print("初始化ROS2节点（多线程版本）...")
    rclpy.init(args=args)
    logger = node.get_logger("side_safety_node")
    print("创建主节点...")
    
    # 创建主节点
    side_safety_node = SideSafetyNode()
    print("主节点创建完成")

    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(side_safety_node, freq=0.1, spin_interval=0)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"side_safety_node异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁时上报异常
        try:
            side_safety_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")
        
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
        run_single_node()