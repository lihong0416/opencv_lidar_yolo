from algorithms_package.algl_utils.config_util import get_algl_config
from algorithms_package.configs.algl_config_base import AlglStackLandDetectConfig
from rtg_common_package import plc_utils
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from algorithms_package.algorithms.yolov8.predictor.kpt_predictor import YOLOv8Pose
from algorithms_package.algorithms.yolov8.predictor.det_predictor import YOLOv8Det
from algorithms_package.configs import config_det_stackland_v8, config_kpt_cntr_corner
import rclpy
from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg import CameraMsg
from rtg_algorithm_interfaces.msg import StackLandDetMsg
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeBase
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
import cv2
from std_msgs.msg import Header
from loguru import logger
from loguru._logger import Logger as _Logger
import threading
import queue
import time
from rtg_common_package.base.camera_base import FrameStruct
from rclpy.qos import qos_profile_sensor_data
import os
from algorithms_package.algl_utils.ImageProcess import ImageProcess
import traceback
import copy

ALGL_CONFIG: AlglStackLandDetectConfig = get_algl_config()

class StackLandDetectNode(AlgorithmServiceNodeBase):
    def __init__(self):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        
        AlgorithmServiceNodeBase.__init__(self, self.alg_dao.get_by_id(7))

        self.logger:_Logger = logger # type: ignore
        self.logger.add(
                sink=ALGL_CONFIG.LOG_SINK,
                format=ALGL_CONFIG.LOG_FORMAT,
                rotation=ALGL_CONFIG.LOG_ROTATION,
                retention=ALGL_CONFIG.LOG_RETENTION,
                level=ALGL_CONFIG.LOG_LEVEL,
                filter=self.get_name()
            )
        self.logger.info(f"StackLandDetectNode device (name, id) list:\
                        {[(self.config.device_list[i].name, self.config.device_list[i].id ) for i in range(len(self.config.device_list))]}")
        
        qos_profile_sensor_data.depth=1
        self.stack_land_detect_publisher: Publisher = self.create_publisher(
            msg_type=StackLandDetMsg,
            topic="/algl/StackLandDetMsg",
            qos_profile=qos_profile_sensor_data
        )

        self.timer = self.create_timer(
            timer_period_sec=0.05,
            callback=self._timer_callback
        )
        # TODO : 配置需要传感器输入
        # 初始化
        # self.stack_land_detector = YOLOv5Detector.from_config(config_det_stackland)
        self.stack_land_detector = YOLOv8Det.from_config(config_det_stackland_v8)
        # self.cntr_corner_detector = YOLOv5Detector.from_config(config_det_cntr_corner)
        self.corner_kpts_predictor = YOLOv8Pose.from_config(config_kpt_cntr_corner)
        # self.lstm_predictor = DLPredictor('./')
        
        self.image_process = ImageProcess()

        # 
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

        self.cam2pos = ALGL_CONFIG.CAM_2_POS

        self.c4_queue = queue.Queue(maxsize=1)
        self.c5_queue = queue.Queue(maxsize=1)
        self.c6_queue = queue.Queue(maxsize=1)
        self.c7_queue = queue.Queue(maxsize=1)

        threading.Thread(target=self._process_images, daemon=True).start()

    def _process_images(self, ):
        while True:
            time.sleep(0.04)
            for cam_queue, cam_id in [
                (self.c4_queue, '15'),
                (self.c5_queue, '16'),
                (self.c6_queue, '17'),
                (self.c7_queue, '18')]:
                try:
                    img = cam_queue.get_nowait()
                    if self.plc_info.spreader_lock == True and self.plc_info.hoist_height>4.8:
                         # TODO : 不推理17 、 18
                        if int(cam_id) == 17 or int(cam_id) == 18:
                            continue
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
                        # TODO 未检测到的判断
                        points = res.keypoints.data.cpu().numpy()[0] # type: ignore
                        # self._kpts_process(points, cam_id)
                        self._kpts_process_crop(points, cam_id, crop_x1, crop_y1)
                        
                        if ALGL_CONFIG.DEBUG:
                            res_match = {
                                "15": self.LD_res,
                                "16": self.RD_res,
                                "17": self.RU_res,
                                "18": self.LU_res,
                            }
                            # res_match[cam_id]["res_img"] = res.plot(line_width=3,)   
                            # res_match[cam_id]['img'] = img

                            img[crop_y1:crop_y2, crop_x1:crop_x2] = res.plot(line_width=3,)
                            res_match[cam_id]["res_img"] = img   
                            res_match[cam_id]['img'] = origin_img             
                    else:                   
                        res = self.stack_land_detector.infer(img)[0]
                        boxes = res.boxes.data.cpu().numpy() # type: ignore
                        self._boxes_process(boxes, cam_id)
                        
                        if ALGL_CONFIG.DEBUG:
                            res_match = {
                                "15": self.LD_res,
                                "16": self.RD_res,
                                "17": self.RU_res,
                                "18": self.LU_res,
                            }                            
                            res_match[cam_id]["res_img"] = res.plot(line_width=3,)  
                            res_match[cam_id]['img'] = img    

                except queue.Empty:
                    continue
                
                except Exception as e:
                    self.logger.error(f"[c4_stack_land_queue] error: {traceback.format_exc()}")
    
    def _boxes_process(self, boxes, cam_id: str):
        res_match = {
            "15": self.LD_res,
            "16": self.RD_res,
            "17": self.RU_res,
            "18": self.LU_res,
        }

        line_res_lst = []
        lock_res_lst = []
        target = None
        
        for x1, y1, x2, y2, score, cls_id in boxes:
            # {0: 'box_lane', 1: 'locks', 2: 'target'}
            cx, cy = 0.5*(x1+x2), 0.5*(y1+y2)
            w, h = abs(x2-x1), abs(y2-y1)
            if cls_id ==  1: # 'locks':
                lock_res_lst.append([cx, cy, w, h, score])
            elif cls_id ==  0: # 'box_lane':
                if score > 0.85:
                    line_res_lst.append([cx, cy, w, h, score])
            elif cls_id ==  1: #  'target':
                # TODO 判断target在roi范围
                if score > 0.85:
                    target = [cx, cy, w, h, score]
        
        if target is not None: # 按整个黑块删除元素
            target_x_lower, target_x_uper = target[0]-target[2]-50, target[0]+target[2]+50
            target_y_lower, target_y_uper = target[1]-target[3]-50, target[1]+target[3]+50
            for i in range(len(line_res_lst)):
                if (not(target_x_lower < line_res_lst[i][0] < target_x_uper)) \
                    or (not(target_y_lower< line_res_lst[i][1] < target_y_uper)):
                    del line_res_lst[i]           

        line_corner = None
        lock_corner = None

        if len(line_res_lst) < 2:
            # 箱角线少于两个，认为识别出错
            line_pos = None
        else:
            # 通用排序：按x从大到小排（右边在前）
            sorted_line_x_lst = sorted(line_res_lst, key=lambda x: x[0], reverse=True)
            
            if self.cam2pos[cam_id] == 'LU':
                # 左上取右下：x最大前两个中 y 最大的
                if len(sorted_line_x_lst) > 2:
                    sorted_line_y_lst = sorted(sorted_line_x_lst[:2], key=lambda x: x[1], reverse=True)
                    line_pos = sorted_line_y_lst[0]
                else: # 两个取右侧
                    line_pos = sorted_line_x_lst[0]
                line_corner_x = int(line_pos[0] - (line_pos[2] / 2))
                line_corner_y = int(line_pos[1] - (line_pos[3] / 2))
                line_corner = tuple([line_corner_x, line_corner_y])

            elif self.cam2pos[cam_id] == 'LD':
                if len(sorted_line_x_lst) > 2: # 有四个，左下取右上：x最大前两个中 y 最小的
                    sorted_line_y_lst = sorted(sorted_line_x_lst[:2], key=lambda x: x[1])
                    line_pos = sorted_line_y_lst[0]
                else: # 两个取右侧
                    line_pos = sorted_line_x_lst[0]
                line_corner_x = int(line_pos[0] - (line_pos[2] / 2))
                line_corner_y = int(line_pos[1] + (line_pos[3] / 2))
                line_corner = tuple([line_corner_x, line_corner_y])

            elif self.cam2pos[cam_id] == 'RU':
                if len(sorted_line_x_lst) > 2: # 有四个，右上取左下：x最小前两个中 y 最大的
                    sorted_line_y_lst = sorted(sorted_line_x_lst[-2:], key=lambda x: x[1], reverse=True)
                    line_pos = sorted_line_y_lst[0]
                else:# 有两个，取左侧一个
                    line_pos = sorted_line_x_lst[-1]

                line_corner_x = int(line_pos[0] + (line_pos[2] / 2))
                line_corner_y = int(line_pos[1] - (line_pos[3] / 2))
                line_corner = tuple([line_corner_x, line_corner_y])

            elif self.cam2pos[cam_id] == 'RD':
                if len(sorted_line_x_lst) > 2:
                # 有四个，右下取左上：x最小前两个中 y 最小的
                    sorted_line_y_lst = sorted(sorted_line_x_lst[-2:], key=lambda x: x[1])
                    line_pos = sorted_line_y_lst[0]
                else: # 有两个，取左侧一个
                    line_pos = sorted_line_x_lst[-1]

                line_corner_x = int(line_pos[0] + (line_pos[2] / 2))
                line_corner_y = int(line_pos[1] + (line_pos[3] / 2))
                line_corner = tuple([line_corner_x, line_corner_y])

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
            res_match[cam_id]['lock'] = tuple([lock_corner[0], lock_corner[1]])
        else:
            res_match[cam_id]['lock'] = tuple([])

        if line_corner is not None:
            # self.lstm_input['line'][self.cam2pos[cam_id]].append(line_corner)
            res_match[cam_id]['line'] = tuple([line_corner[0], line_corner[1]])
        else:
            res_match[cam_id]['line'] = tuple([])
        
        res_match[cam_id]["up_corner"] = tuple([])
        res_match[cam_id]["down_corner"] = tuple([]) 

    # def _kpts_process(self, points, cam_id: str):
    #     res_match = {
    #         "15": self.LD_res,
    #         "16": self.RD_res,
    #         "17": self.RU_res,
    #         "18": self.LU_res,
    #     }
    #     # TODO 一些结果筛选
    #     if len(points) > 0:
    #         res_match[cam_id]["up_corner"] = tuple([int(points[0][0]), int(points[0][1])])
    #     else:
    #         res_match[cam_id]["up_corner"] = tuple([])

    #     res_match[cam_id]["down_corner"] = tuple([]) 
    #     if len(points) > 3: # 置信度高的才认为是下层集装箱角点
    #         if points[3][2] > 0.75:
    #             res_match[cam_id]["down_corner"] = tuple([int(points[3][0]), int(points[3][1])])   

    #     res_match[cam_id]['line'] = tuple([])
    #     res_match[cam_id]['lock'] = res_match[cam_id]["down_corner"]

    def _kpts_process_crop(self, points, cam_id: str, crop_x1, crop_y1):
        res_match = {
            "15": self.LD_res,
            "16": self.RD_res,
            "17": self.RU_res,
            "18": self.LU_res,
        }
        # TODO 一些结果筛选
        if len(points) > 0:
            res_match[cam_id]["up_corner"] = tuple([int(points[0][0])+crop_x1, int(points[0][1])+crop_y1])
        else:
            res_match[cam_id]["up_corner"] = tuple([])

        res_match[cam_id]["down_corner"] = tuple([]) 
        if len(points) > 3: # 置信度高的才认为是下层集装箱角点
            if points[3][2] > 0.75:
                res_match[cam_id]["down_corner"] = tuple([int(points[3][0])+crop_x1, int(points[3][1])+crop_y1])   

        res_match[cam_id]['line'] = tuple([])
        res_match[cam_id]['lock'] = res_match[cam_id]["down_corner"]


    def _put_img_in_queue(self, queue, img):
        """清空并放入图像"""
        if queue.full():
            with queue.mutex:
                queue.queue.clear()
        queue.put(img)

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            if frame is None or frame.frame is None:
                # 单帧为空不需要警告，连续空帧检测由exception_reporter处理
                return 
         
            img = self.image_process.rectify_frame(frame.frame, str(camera_id))

            # cv2.imwrite(f'./{camera_id}.jpg', img)

            if camera_id == 15:
                self._put_img_in_queue(self.c4_queue, img)
            elif camera_id == 16:
                self._put_img_in_queue(self.c5_queue, img)
            elif camera_id == 17:
                self._put_img_in_queue(self.c6_queue, img)
            elif camera_id == 18:
                self._put_img_in_queue(self.c7_queue, img)
            
            res_match = {
                "15": self.LD_res,
                "16": self.RD_res,
                "17": self.RU_res,
                "18": self.LU_res,
            }   
            res_match[str(camera_id)]['img'] = img

        except Exception as e:
            self.logger.error(f"Failed to process camera{camera_id} message: {e}")

    def _camera_callback(self, msg: CameraMsg):
        ''' 已弃用 '''
        pass
    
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

    def _sync_callback(self, *msgs):
        pass
    
    def _rtk_callback(self, msg: RtkMsg):
        raise NotImplementedError
    
    def _laser_callback(self, msg):
        raise NotImplementedError
    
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

        # merge_w, merge_h = 2240, 1360 # 原图1920*1080， 400/200
        # res_merge = np.zeros((merge_h, merge_w, 3), dtype=np.uint8)
        # debug_merge = np.zeros((merge_h, merge_w, 3), dtype=np.uint8)
        for item in res_match.keys():
            if res_match[item]['res_img'] is not None:
                img_pth = os.path.join(save_dir, f"{item}_res.jpg") 
                cv2.imwrite(img_pth, res_match[item]['res_img'][200:-200, 400:-400])

                # res_merge[merge_match[item][2]:merge_match[item][3], 
                #     merge_match[item][0]:merge_match[item][1]] = res_match[item]['res_img'][200:-200, 400:-400]
                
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
                    
            #     debug_merge[merge_match[item][2]:merge_match[item][3], 
            #         merge_match[item][0]:merge_match[item][1]]  = temp_img[200:-200, 400:-400]
            #     # print(item, [merge_match[item][2], merge_match[item][3], merge_match[item][0],merge_match[item][1]])
            
            # img_pth = os.path.join(save_dir, f"debug_merge.jpg")
            # cv2.imwrite(img_pth, debug_merge)
            # img_pth = os.path.join(save_dir, f"result_merge.jpg")
            # cv2.imwrite(img_pth, res_merge)


    def _timer_callback(self):
        # TODO 
        msg = StackLandDetMsg()

        msg.corner_ld = self.LD_res['lock']
        msg.corner_lu = self.LU_res['lock']
        msg.corner_rd = self.RD_res['lock']
        msg.corner_ru = self.RU_res['lock']
        
        if (len(self.LD_res['lock']) > 0) or (len(self.RD_res['lock']) > 0) \
            or (len(self.LU_res['lock']) > 0) or (len(self.LU_res['lock']) > 0):
            msg.has_corner = True

        msg.line_ld = self.LD_res['line']
        msg.line_lu = self.LU_res['line']
        msg.line_rd = self.RD_res['line']
        msg.line_ru = self.RU_res['line']
        
        if (len(self.LD_res['line']) > 0) or (len(self.RD_res['line']) > 0) \
            or (len(self.LU_res['line']) > 0) or (len(self.LU_res['line']) > 0):
            msg.has_line = True

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"stack_land_detect_frame_{id}"
        msg.header = msg_header
        self.stack_land_detect_publisher.publish(msg)

        if ALGL_CONFIG.DEBUG:
            self._debug_img_save()
        

def run_single_node(args=None):
    os.environ['OMP_NUM_THREADS'] = '8'
    from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("algl_stack_land_detect_node")
    stack_land_detect_node = StackLandDetectNode()

    # executor = MultiThreadedExecutor(num_threads=32)
    # executor.add_node(stack_land_detect_node)

    try:
        # executor.spin()
        # rclpy.spin(stack_land_detect_node)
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
        stack_land_detect_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

                