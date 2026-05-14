import traceback
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package import plc_utils
from rtg_common_package.lidar_utils import pc2_to_pcd
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from rtg_common_package.base.camera_base import FrameStruct
import rclpy
from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg import CameraMsg
from rtg_algorithm_interfaces.msg import SideSafetyMsg, RecognizeResult, ImageData, GuidTask, ExecStatusMsg
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
from std_msgs.msg import Header
from rclpy.qos import qos_profile_sensor_data
from loguru import logger
from loguru._logger import Logger as _Logger
import threading
import time
from multiprocessing import Queue, Process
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
from datetime import datetime
from datetime import datetime


def is_point_in_mask(point, mask_points):
    """
    判断某个点是否在多边形区域内
    mask_points为多边形顶点组成的数组，(N, 2) array
    point : (float, float)，元组形式
    """
    polygon = MPLPath(mask_points)
    flag = polygon.contains_point(point)  # 返回True或者False
    return flag


class SideSafetyWorker(Process):
    """Side Safety检测Worker进程"""
    
    def __init__(self, input_queue_list, output_queue, worker_id, worker_type="default"):
        super().__init__()
        self.input_queue_list = input_queue_list  # 该Worker负责的相机队列列表
        self.output_queue = output_queue
        self.worker_id = worker_id
        self.worker_type = worker_type  # "lock_button", "daoban", "fya_daoban"
        
        # 模型将在run方法中初始化
        self.truck_lift_detector = None
        self.c2_detector = None
        self.c22_detector = None
        self.fya_daoban_detector = None
        
        # 处理速度统计
        self.processed_frames = 0
        self.start_time = time.time()
        self.last_speed_log_time = time.time()
        self.last_fps_calc_time = time.time()
        self.last_fps_frame_count = 0
        
        self.logger = None

    def safe_log(self, level, message):
        """安全的日志记录方法，在logger未初始化时使用print作为后备"""
        if self.logger is not None:
            if level == 'info':
                self.logger.info(message)
            elif level == 'warning':
                self.logger.warning(message)
            elif level == 'error':
                self.logger.error(message)
        else:
            # 如果logger还没初始化，使用print作为后备
            print(f"[Worker{self.worker_id}] {message}")

    def save_debug_image(self, img, cam_id, save_path):
        """保存debug图像"""
        try:
            import os
            os.makedirs(save_path, exist_ok=True)
            filename = f"{cam_id}_side_safety.jpg"
            filepath = os.path.join(save_path, filename)
            cv2.imwrite(filepath, img)
        except Exception as e:
            self.safe_log('error', f"Worker{self.worker_id} 保存debug图像失败: {e}")

    def run(self):
        """Worker进程主循环"""
        # 在进程内初始化logger
        from loguru import logger
        self.logger = logger.bind(worker_id=self.worker_id)
        
        # 在进程内初始化模型 - 根据Worker类型加载对应模型
        from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
        from algorithms_package.configs import config_det_truck_lift, config_det_c2_plate, config_det_c22_plate, config_det_fya_daoban
        
        # 根据Worker类型加载对应的检测模型
        if self.worker_type == "lock_button":
            # 锁钮检测Worker：只加载锁钮检测模型
            self.truck_lift_detector = YOLOv5Detector.from_config(config_det_truck_lift)
            self.logger.info(f"Worker{self.worker_id} 锁钮检测模型加载成功")
        elif self.worker_type == "daoban":
            # 导板检测Worker：加载C2和C22导板检测模型
            self.c2_detector = YOLOv5Detector.from_config(config_det_c2_plate)
            self.c22_detector = YOLOv5Detector.from_config(config_det_c22_plate)
            self.logger.info(f"Worker{self.worker_id} 导板检测模型加载成功")
        elif self.worker_type == "fya_daoban":
            # 防压导板检测Worker：只加载防压导板检测模型
            self.fya_daoban_detector = YOLOv5Detector.from_config(config_det_fya_daoban)
            self.logger.info(f"Worker{self.worker_id} 防压导板检测模型加载成功")
        else:
            self.logger.error(f"Worker{self.worker_id} 未知的Worker类型: {self.worker_type}")
            return
        
        # 使用主节点的图像保存路径
        save_path = './debug_img_save/side_safety/'
        os.makedirs(save_path, exist_ok=True)

        while True:
            try:
                tik = time.time()
                
                # 分组处理：一次处理该组的所有图片
                batch_items = []
                batch_images = []
                batch_cam_ids = []
                
                # print("init input_queue_list" + str(len(self.input_queue_list)))
                # # 检查所有相机队列是否有数据
                has_data = False
                for queue in self.input_queue_list:
                    if queue.qsize() > 0:
                        has_data = True
                        break
                
                # print(str(has_data))
                if not has_data:
                    time.sleep(0.05)
                    continue

                # print(" has_data")
                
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
                current_time = time.time()
                # FPS日志已移除，改为在camera callback中记录
                
            except Exception as e:
                self.safe_log('error', f"Worker{self.worker_id} 处理错误: {e}")
                import traceback
                self.safe_log('error', traceback.format_exc())
                time.sleep(0.1)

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
            self.safe_log('error', f"Worker{self.worker_id} 锁钮检测错误: {e}")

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
            self.safe_log('error', f"Worker{self.worker_id} 导板检测错误: {e}")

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
            self.safe_log('error', f"Worker{self.worker_id} 防压导板检测错误: {e}")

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
            self.safe_log('error', f"Worker{self.worker_id} 绘制检测结果错误: {e}")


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
    
    # 只有在有图像时才绘制连线
    if img0 is not None:
        cv2.line(img0, (int(obj1_x), int(obj1_y)), (int(obj2_x), int(obj2_y)), (0, 0, 255), thickness=2)
    
    # 计算连线与水平方向夹角
    angle_deg = get_angle((obj1_x, obj1_y), (obj2_x, obj2_y))
    return x, y, angle_deg, img0


def smart_image_compress(img, camera_id, target_size=(640, 640)):
    """
    智能图像压缩函数
    根据相机类型选择不同的压缩策略
    
    Args:
        img: 输入图像
        camera_id: 相机ID
        target_size: 目标尺寸，默认(640, 640)
    
    Returns:
        compressed_img: 压缩后的图像
    """
    if img is None:
        return img
    
    h, w = img.shape[:2]
    
    # 根据相机ID判断相机类型
    if camera_id == 38:  # C22相机 - 4K矫正相机
        # 4K相机：先缩放到1280宽度，保持宽高比
        target_width = 1280
        scale = target_width / w
        new_h, new_w = int(h * scale), int(w * scale)
        resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # 然后缩放到目标尺寸，保持宽高比
        scale_final = min(target_size[0] / new_w, target_size[1] / new_h)
        final_w, final_h = int(new_w * scale_final), int(new_h * scale_final)
        compressed_img = cv2.resize(resized_img, (final_w, final_h), interpolation=cv2.INTER_LINEAR)
        
        # 添加填充到目标尺寸
        pad_w = target_size[0] - final_w
        pad_h = target_size[1] - final_h
        top, bottom = pad_h // 2, pad_h - (pad_h // 2)
        left, right = pad_w // 2, pad_w - (pad_w // 2)
        
        compressed_img = cv2.copyMakeBorder(compressed_img, top, bottom, left, right, 
                                          cv2.BORDER_CONSTANT, value=(114, 114, 114))
        
    else:  # 其他相机 - 2K相机
        # 2K相机：直接缩放到目标尺寸，保持宽高比
        scale = min(target_size[0] / w, target_size[1] / h)
        new_w, new_h = int(w * scale), int(h * scale)
        compressed_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # 添加填充到目标尺寸
        pad_w = target_size[0] - new_w
        pad_h = target_size[1] - new_h
        top, bottom = pad_h // 2, pad_h - (pad_h // 2)
        left, right = pad_w // 2, pad_w - (pad_w // 2)
        
        compressed_img = cv2.copyMakeBorder(compressed_img, top, bottom, left, right, 
                                          cv2.BORDER_CONSTANT, value=(114, 114, 114))
    
    return compressed_img


class SideSafetyNode(AlgorithmServiceNodeWithExceptionReporter):
    def __init__(self, c14_det_queue=None, c15_det_queue=None, c16_det_queue=None, c17_det_queue=None,
                 c2_queue=None, c22_queue=None, fya_daoban_queue=None, worker_result_queue=None):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()

        super().__init__(self.alg_dao.get_by_id(5))

        self.logger:_Logger = logger # type: ignore
        self.logger.add(
                sink=ALGL_CONFIG.LOG_SINK,
                format=ALGL_CONFIG.LOG_FORMAT,
                rotation=ALGL_CONFIG.LOG_ROTATION,
                retention=ALGL_CONFIG.LOG_RETENTION,
                level=ALGL_CONFIG.LOG_LEVEL
            )

        self._init_guid_task_subscriber()
        self._init_exec_status_subscriber()

        self.guid_task = None
        # 测试用
        self.guid_task = GuidTask(
            in_guid=True, # 引导状态
            lane_id='00', # 车道号 
            pick_or_drop=2, # 抓放箱 1-pick 2-drop
            truck_id='JV1', # 
            ignore_truck=False,
            cntr_size=20,
            truck_pos='front', # front/rear
            truck_type='ITK'
        )
        # 测试用
        self.exec_status = None
        self.object_height = 0.0  # 箱高信息
        self.is_tall = False      # 是否高箱
        # 测试用，先手动设置值
        self.is_tall = True


        self.logger.info(f"SideSafetyNode device (name, id) list:\
                        {[(self.config.device_list[i].name, self.config.device_list[i].id ) for i in range(len(self.config.device_list))]}")
        qos_profile_sensor_data.depth=1
        self.side_safety_publisher: Publisher = self.create_publisher(
            msg_type=SideSafetyMsg,
            topic="/algl/SideSafetyMsg",
            qos_profile=qos_profile_sensor_data
        )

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

        # 使用传入的队列或创建新的队列
        self.c2_queue = c2_queue if c2_queue is not None else Queue(maxsize=1)
        self.c22_queue = c22_queue if c22_queue is not None else Queue(maxsize=1)
        self.c14_det_queue = c14_det_queue if c14_det_queue is not None else Queue(maxsize=1)
        self.c15_det_queue = c15_det_queue if c15_det_queue is not None else Queue(maxsize=1)
        self.c16_det_queue = c16_det_queue if c16_det_queue is not None else Queue(maxsize=1)
        self.c17_det_queue = c17_det_queue if c17_det_queue is not None else Queue(maxsize=1)
        self.fya_daoban_queue = fya_daoban_queue if fya_daoban_queue is not None else Queue(maxsize=1)
        
        # Worker结果队列
        self.worker_result_queue = worker_result_queue if worker_result_queue is not None else Queue(maxsize=10)
        self.workers = []  # Worker进程列表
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

        # 记录节点启动信息
        self.logger.info("侧箱安全节点已启动，开始监控C15、C16、C2摄像头心跳状态")

        # 如果队列是从外部传入的，说明Worker进程已经在外部启动
        if worker_result_queue is not None:
            self.logger.info("使用外部Worker进程，启动结果处理线程")
            # 启动Worker结果处理线程
            threading.Thread(target=self._process_worker_results, daemon=True).start()
        else:
            # 启动Worker进程（延迟启动，避免阻塞初始化）
            self._start_workers_delayed()
            # 启动Worker结果处理线程
            threading.Thread(target=self._process_worker_results, daemon=True).start()

    def _start_workers_delayed(self):
        """延迟启动Worker进程，避免阻塞节点初始化"""
        def delayed_start():
            time.sleep(3)  # 等待3秒让节点完全初始化
            self.logger.info("开始启动Worker进程...")
            
            # 创建Worker进程
            self.workers = []
            
            # 锁钮检测Worker
            lock_button_queues = [self.c14_det_queue, self.c15_det_queue, self.c16_det_queue, self.c17_det_queue]
            lock_button_worker = SideSafetyWorker(lock_button_queues, self.worker_result_queue, 0, "lock_button")
            self.workers.append(lock_button_worker)
            
            # 导板检测Worker
            daoban_queues = [self.c2_queue, self.c22_queue]
            daoban_worker = SideSafetyWorker(daoban_queues, self.worker_result_queue, 1, "daoban")
            self.workers.append(daoban_worker)
            
            # 防压导板检测Worker
            fya_daoban_queues = [self.fya_daoban_queue]
            fya_daoban_worker = SideSafetyWorker(fya_daoban_queues, self.worker_result_queue, 2, "fya_daoban")
            self.workers.append(fya_daoban_worker)
            
            # 启动所有Worker
            for i, worker in enumerate(self.workers):
                worker.start()
                worker_types = ["锁钮检测", "导板检测", "防压导板检测"]
                self.logger.info(f"{worker_types[i]}Worker{i}进程已启动")
            
            self.logger.info("所有Worker进程启动完成")
        
        threading.Thread(target=delayed_start, daemon=True).start()

    def _stop_workers(self):
        """停止所有Worker进程"""
        self.logger.info("正在停止Worker进程...")
        if hasattr(self, 'workers'):
            for i, worker in enumerate(self.workers):
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=5.0)
                    if worker.is_alive():
                        self.logger.warning(f"Worker{i}进程未能正常终止，强制杀死")
                        worker.kill()
                    else:
                        self.logger.info(f"Worker{i}进程已正常终止")
        self.logger.info("所有Worker进程已停止")

    def _process_worker_results(self):
        """处理Worker检测结果"""
        self.logger.info("Worker结果处理线程已启动")
        while True:
            try:
                # 获取Worker结果
                result = self.worker_result_queue.get(timeout=1.0)
                
                # 根据结果类型处理
                if result['type'] == 'lock_button':
                    self._handle_lock_button_result(result)
                elif result['type'] == 'daoban':
                    self._handle_daoban_result(result)
                elif result['type'] == 'fya_daoban':
                    self._handle_fya_daoban_result(result)
                    
            except:
                # 超时或其他异常，继续循环
                time.sleep(0.01)
                continue

    def _handle_lock_button_result(self, result):
        """处理锁钮检测结果"""
        try:
            cam_id = result['cam_id']
            detections = result['detections']
            if len(detections) > 0:
                # 处理检测结果 - 直接处理检测数据，不保存图像
                lock_button_cnt = 0
                for class_id, class_name, score, p1p2, oxywh in detections:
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
                        lock_button_cnt += 1
                        if self.old_container_lock['result'] != '1':
                            self.old_container_lock = self.container_lock
                            self.send_msg()
                if lock_button_cnt > 0:
                    print("cam_res", "cam_id=", cam_id, "lock counts=", lock_button_cnt, )
                    print("lidar_res", "cam_id=", cam_id, "lock counts=", lock_button_cnt, )                
                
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
            self.logger.error(f"处理锁钮检测结果错误: {e}")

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
            
            # 将检测结果传递给防压导板检测逻辑
            self._detect_fya_daoban_frame(detections)
        except Exception as e:
            self.logger.error(f"处理防压导板检测结果错误: {e}")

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
            # 根据箱高判断是否为高箱
            self.is_tall = self.object_height > 3.0
        else:
            self.object_height = 0.0
            self.is_tall = False
        # 测试用，先手动设置值
        self.is_tall = False

    # 原来的_process_truck_lift_images方法已被LockButtonWorker替代

    def truck_lift_obj_process(self, obj_lst, cam, img):
        # 锁钮：lock_button,导板：guide，锁孔：keyhole，外集卡导板：outside_guide
        lock_button_cnt = 0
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
                lock_button_cnt += 1
                if self.old_container_lock['result'] != '1':
                    self.old_container_lock = self.container_lock
                    self.send_msg()
        print("cam_res", "cam_id=", cam, "lock counts=", lock_button_cnt, )
        print("lidar_res", "cam_id=", cam, "lock counts=", lock_button_cnt, )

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


    def _detect_fya_daoban_frame(self, detections):
        """防压导板单帧检测逻辑（使用Worker检测结果）"""
        print('_detect_fya_daoban_frame')
        try:
            # 检查集卡引导任务和PLC状态
            if not self._check_fya_daoban_conditions():
                # 检测条件不满足时，保持默认安全状态
                self.fya_daoban_safety = True
                self.fya_daoban_safety_elec = True
                self.fya_daoban_safety_power = True
                return
            
            # 条件满足，开始检测并输出详细状态
            self.logger.info("开始防压导板检测（使用Worker检测结果）...")
            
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
            is_tall = self.is_tall    # 使用从ExecStatusMsg获取的真实箱高信息, # 测试用，先手动设置值
            is_tall = self.is_tall    # 使用从ExecStatusMsg获取的真实箱高信息, # 测试用，先手动设置值
            cntr_angle = 0             # 获取吊具偏转角度作为集装箱偏转角度
            truck_angle = 0            # 集卡停放的偏转角度
            all_target_list = []
            long_target_list = []  # 长导板列表
            flag_list = []  # 梯子列表（corner类别）
            config_info = get_config_C22_652(is_tall)
            small_area = config_info['small_area']
            big_area = config_info['big_area']
            
            # 检查高度范围 - 吊具下降到某一高度开始检测
            if spreader_h > config_info['obj_h']:
                # 高度不在检测范围内时，保持默认安全状态
                self.fya_daoban_safety = True
                self.fya_daoban_safety_elec = True
                self.fya_daoban_safety_power = True
                self.fya_daoban_res_history = []     # 初始化检测结果列表
                self.fya_daoban_res_history = []     # 初始化检测结果列表
                return

            # 检查检测结果是否有效
            if len(detections) == 0:
                self.logger.info("防压导板检测：没有检测到任何目标，保持默认安全状态")
                # 没有检测到目标时，保持默认安全状态
                self.fya_daoban_safety = True
                self.fya_daoban_safety_elec = True
                self.fya_daoban_safety_power = True
                return
            
            self.logger.info(f"防压导板检测：检测到{len(detections)}个目标")
            
            # 处理检测结果
            for class_id, class_name, score, p1p2, oxywh in detections:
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
                
                if class_name == 'corner':  # 梯子检测
                    flag_list.append([x1, y1, x2, y2])

            print(f'len_detections: {len(detections)}')
            print(f'len_all_target_list: {len(all_target_list)}')
            print(f'len_long_target_list: {len(long_target_list)}')
            print(f'len_flag_list: {len(flag_list)}')
            print(f'len_flag_list: {len(flag_list)}')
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
                truck_x, truck_y, truck_angle, _ = get_center_point(sorted_all_target, None, center_pos='up')

            # 根据新逻辑计算动力房侧安全状态
            if is_safety_elec:
                ladder_x, ladder_y = 0, 0
                if len(long_target_list) == 1:
                    target_x = (long_target_list[0][0] + long_target_list[0][2])/2
                    target_y = long_target_list[0][1]   # 检测框上边缘中心点
                else:
                    if len(long_target_list) > 1:
                        sorted_long_target = sorted(long_target_list, key=lambda x: x[0])
                        target_x, target_y, _, _ = get_center_point(sorted_long_target, None, center_pos='up')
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
                    ladder_x, ladder_y, cntr_angle, _ = get_center_point(flag_list, None, center_pos='down')
                
                if ladder_x > 0 and ladder_y > 0:  # 确保有有效的梯子位置
                    y = target_y - (ladder_y + config_info['pixel_dis'])
                    print(f'######## y ########: {y:.1f}')
                    print(f'######## y ########: {y:.1f}')
                    if y <= config_info['pixel_daoban']:
                        is_safety_power = True
                        self.logger.info(f"防压导板检测：动力房侧安全 (像素距离{y:.1f} <= 阈值{config_info['pixel_daoban']})")
                    else:
                        is_safety_power = False
                        self.logger.info(f"防压导板检测：动力房侧不安全 (像素距离{y:.1f} > 阈值{config_info['pixel_daoban']})")
                    
                    # 计算实际距离
                    actual_dis = 0.01 * 0.476190476 * (target_y - ladder_y)

            # 计算角度差
            delta_angle = abs(cntr_angle - truck_angle)
            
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
            
            num_res = 10
            # 保持最近10帧的结果
            if len(self.fya_daoban_res_history) > num_res:
                self.fya_daoban_res_history.pop(0)
            
            while len(self.fya_daoban_res_history) < num_res:
                self.fya_daoban_res_history.append(1)
            
            # 连续10帧都安全才认为安全
            # if sum(self.fya_daoban_res_history) == num_res:
            if sum(self.fya_daoban_res_history) / num_res >= 0.8:
                is_safety = True
                self.logger.info(f"防压导板检测：最近{len(self.fya_daoban_res_history)}帧中{sum(self.fya_daoban_res_history)}帧安全，总体判断为安全")
                self.logger.info(f"防压导板检测：最近{len(self.fya_daoban_res_history)}帧中{sum(self.fya_daoban_res_history)}帧安全，总体判断为安全")
            else:
                is_safety = False
                self.logger.info(f"防压导板检测：最近{len(self.fya_daoban_res_history)}帧中{sum(self.fya_daoban_res_history)}帧安全，总体判断为不安全")

            # 更新状态变量
            self.fya_daoban_safety_elec = is_safety_elec
            self.fya_daoban_safety_power = is_safety_power
            self.fya_daoban_safety = is_safety
            # 持续输出当前状态
            self.logger.info(f"防压导板当前检测高度: (hoist_height={spreader_h:.2f}m)")
            self.logger.info(f"防压导板当前帧检测结果 - 电气房侧:{'安全' if is_safety_elec else '不安全'}, 动力房侧:{'安全' if is_safety_power else '不安全'}, 角度差:{delta_angle:.2f}°, 当前帧:{'安全' if is_frame_safety else '不安全'}, 上报检测结果 : {'安全' if is_safety else '不安全'}")
            self.logger.info(f"防压导板当前检测高度: (hoist_height={spreader_h:.2f}m)")
            self.logger.info(f"防压导板当前帧检测结果 - 电气房侧:{'安全' if is_safety_elec else '不安全'}, 动力房侧:{'安全' if is_safety_power else '不安全'}, 角度差:{delta_angle:.2f}°, 当前帧:{'安全' if is_frame_safety else '不安全'}, 上报检测结果 : {'安全' if is_safety else '不安全'}")
            
            # 只在状态变化时输出警告并上报
            if self.fya_daoban_prev_safety != is_safety:
                if is_safety:
                    self.logger.warning("防压导板检测：状态从危险变为安全！")
                else:
                    self.logger.warning("防压导板检测：检测到压导板危险！")
                self.fya_daoban_prev_safety = is_safety
                # 状态变化时立即上报
                self.send_msg()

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
            config_info = get_config_C22_652(self.is_tall)  # 假设高箱
            config_info = get_config_C22_652(self.is_tall)  # 假设高箱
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
        """优化的队列操作 - 减少清空开销"""
        try:
            # 优化：只清空一个，避免清空多个的开销
            clear_start = time.time()
            clear_count = 0
            try:
                # 只尝试清空一个，避免循环清空的开销
                queue.get_nowait()
                clear_count = 1
            except:
                pass  # 队列为空，正常
            clear_time = time.time() - clear_start
            
            # 放入队列
            put_start = time.time()
            try:
                queue.put_nowait(img)
                put_success = True
            except:
                # 如果队列满了，丢弃当前图像，避免阻塞
                put_success = False
            put_time = time.time() - put_start
            
        except Exception as e:
            self.logger.error(f"队列操作异常: {e}")

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            # 检查是否有有效的帧数据
            if frame is None or frame.frame is None:
                return
            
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
            
            heartbeat_start = time.time()
            heartbeat_time = time.time() - heartbeat_start
            self._fps_stats[camera_id]['total_heartbeat_time'] += heartbeat_time
            self._fps_stats[camera_id]['max_heartbeat_time'] = max(self._fps_stats[camera_id]['max_heartbeat_time'], heartbeat_time)
                
            # 2. 图像校正性能分析 - 回到主进程处理，减少传输量
            rectify_start = time.time()
            img = self.image_process.rectify_frame(frame.frame, str(camera_id))
            rectify_time = time.time() - rectify_start
            self._fps_stats[camera_id]['total_rectify_time'] += rectify_time
            self._fps_stats[camera_id]['max_rectify_time'] = max(self._fps_stats[camera_id]['max_rectify_time'], rectify_time)
            
            # 3. 智能图像压缩 - 暂时禁用，保留代码供将来性能优化使用
            # compress_start = time.time()
            # 
            # # 对图像进行智能压缩
            # img_compressed = smart_image_compress(img, camera_id)
            # compress_time = time.time() - compress_start
            # 
            # # 记录压缩性能统计
            # if camera_id not in self._fps_stats:
            #     self._fps_stats[camera_id]['total_compress_time'] = 0.0
            #     self._fps_stats[camera_id]['max_compress_time'] = 0.0
            # self._fps_stats[camera_id]['total_compress_time'] += compress_time
            # self._fps_stats[camera_id]['max_compress_time'] = max(self._fps_stats[camera_id]['max_compress_time'], compress_time)
            
            # 暂时直接使用原始图像，不进行压缩
            img_compressed = img
            
            # 4. 队列操作性能分析 - 暂时只传递原始图像，简化逻辑
            queue_start = time.time()
            image_data = {
                'image': img,  # 直接使用原始图像
                'cam_id': str(camera_id),
                'timestamp': time.time()
            }
            
            if camera_id == 25:
                self._put_img_in_queue(self.c14_det_queue, image_data)
            elif camera_id == 26:
                self._put_img_in_queue(self.c15_det_queue, image_data)
            elif camera_id == 27:
                self._put_img_in_queue(self.c16_det_queue, image_data)
            elif camera_id == 28:
                self._put_img_in_queue(self.c17_det_queue, image_data)
            elif camera_id == 13:
                self._put_img_in_queue(self.c2_queue, image_data)
            elif camera_id == 38:
                self._put_img_in_queue(self.c22_queue, image_data)
                # 同时将C22图像放入防压导板检测队列
                self._put_img_in_queue(self.fya_daoban_queue, image_data)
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
                
                # self.logger.info(f"Camera {camera_id} 性能统计: FPS={fps:.2f}, "
                #                f"总时间={avg_callback*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_callback_time']*1000:.1f}ms), "
                #                f"心跳={avg_heartbeat*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_heartbeat_time']*1000:.1f}ms), "
                #                f"校正={avg_rectify*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_rectify_time']*1000:.1f}ms), "
                #                f"队列={avg_queue*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_queue_time']*1000:.1f}ms)")
                # self.logger.info(f"Camera {camera_id} 性能统计: FPS={fps:.2f}, "
                #                f"总时间={avg_callback*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_callback_time']*1000:.1f}ms), "
                #                f"心跳={avg_heartbeat*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_heartbeat_time']*1000:.1f}ms), "
                #                f"校正={avg_rectify*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_rectify_time']*1000:.1f}ms), "
                #                f"队列={avg_queue*1000:.1f}ms(最高{self._fps_stats[camera_id]['max_queue_time']*1000:.1f}ms)")
                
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
        result.images = [image_data]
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
        # 停止所有Worker进程
        if hasattr(self, 'workers'):
            self._stop_workers()
        
        super().destroy_node()

def run_single_node(args=None, use_shared_memory=True):
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
    from rclpy import node
    
    # 设置multiprocessing启动方法为spawn，避免CUDA上下文问题
    import multiprocessing
    try:
        multiprocessing.set_start_method('spawn', force=True)
        print("设置multiprocessing启动方法为spawn")
    except RuntimeError:
        # 如果已经设置过启动方法，忽略错误
        pass
    
    # 创建Worker进程队列
    from multiprocessing import Queue
    
    # 锁钮检测队列 - 普通队列
    c14_det_queue = Queue(maxsize=1)
    c15_det_queue = Queue(maxsize=1)
    c16_det_queue = Queue(maxsize=1)
    c17_det_queue = Queue(maxsize=1)
    
    # 导板检测队列 - 普通队列
    c2_queue = Queue(maxsize=1)
    c22_queue = Queue(maxsize=1)
    
    # 防压导板检测队列 - 普通队列
    fya_daoban_queue = Queue(maxsize=1)
    
    # Worker结果队列
    worker_result_queue = Queue(maxsize=10)
    
    # 创建Worker进程
    print("创建Worker进程...")
    workers = []
    
    # # 锁钮检测Worker
    # lock_button_queues = [c14_det_queue, c15_det_queue, c16_det_queue, c17_det_queue]
    # lock_button_worker = SideSafetyWorker(lock_button_queues, worker_result_queue, 0, "lock_button")
    # workers.append(lock_button_worker)
    
    # # 导板检测Worker
    # daoban_queues = [c2_queue, c22_queue]
    # daoban_worker = SideSafetyWorker(daoban_queues, worker_result_queue, 1, "daoban")
    # workers.append(daoban_worker)
    
    # 防压导板检测Worker
    fya_daoban_queues = [fya_daoban_queue]
    fya_daoban_worker = SideSafetyWorker(fya_daoban_queues, worker_result_queue, 2, "fya_daoban")
    workers.append(fya_daoban_worker)
    
    # 启动所有Worker进程
    for i, worker in enumerate(workers):
        worker.start()
        worker_types = ["锁钮检测", "导板检测", "防压导板检测"]
        print(f"{worker_types[i]}Worker{i}进程已启动")
    
    print("所有Worker进程启动完成")
    
    # 初始化ROS2节点
    print("初始化ROS2节点...")
    rclpy.init(args=args)
    logger = node.get_logger("side_safety_node")
    print("创建主节点...")
    
    # 创建主节点，传入队列
    side_safety_node = SideSafetyNode(
        c14_det_queue, c15_det_queue, c16_det_queue, c17_det_queue,
        c2_queue, c22_queue, fya_daoban_queue, worker_result_queue
    )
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
        
        # 强制终止所有worker进程
        for w in workers:
            if w.is_alive():
                w.terminate()
                w.join(timeout=2)  # 等待2秒
                if w.is_alive():
                    w.kill()  # 强制杀死
                    w.join()
        
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
        run_single_node()