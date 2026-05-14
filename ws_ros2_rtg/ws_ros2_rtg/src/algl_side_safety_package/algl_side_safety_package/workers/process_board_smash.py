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
from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
from algorithms_package.configs import config_det_fya_daoban
from algorithms_package.algl_utils.config_util import get_algl_config
from loguru import logger
from loguru._logger import Logger as _Logger
from matplotlib.path import Path as MPLPath
from rtg_common_package.data_objects.enums.rtg_enum import SpreaderSizeEnum


def get_config_C22_652(is_tall):   
    """从配置文件获取防压导板检测配置"""
    ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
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
        'obj_h_min': container_config.get('obj_h_min'),     # 吊具下降到 obj_h_min 时才进入检测窗口
        'offset_param': container_config['offset_param'],   # 吊具上两个梯子下边缘中心点连线的中心点到集装箱下边缘之间的像素距离
        'power_thresh': fya_config['power_thresh'],   # 像素距离阈值：超过该值，动力房侧导板不安全
        'long_daoban_w': fya_config['long_daoban_w'],     # 长导板检测框宽度阈值，检测框宽度大于该值即为长导板
        'long_daoban_h': fya_config['long_daoban_h'],     # 长导板检测框高度阈值
        'angle': fya_config['angle']                       # 集装箱偏转与集卡停放偏转的最大容忍角度
    }
    return config_info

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

def is_point_in_mask(point, mask_points):
    """
    判断某个点是否在多边形区域内
    mask_points为多边形顶点组成的数组，(N, 2) array
    point : (float, float)，元组形式
    """
    polygon = MPLPath(mask_points)
    flag = polygon.contains_point(point)  # 返回True或者False
    return flag




class BoardSmashProcess(Process):
    def __init__(self, input_queue:Queue, output_queue:Queue, ):
        super().__init__(daemon=True)
        self.ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
        self.input_queue = input_queue
        self.output_queue = output_queue
        
        self.fya_daoban_prev_safety = True
        self.fya_daoban_safety = True
        self.fya_daoban_safety_elec = True
        self.fya_daoban_safety_power = True
        self.fya_daoban_res_history = []     # 初始化检测结果列表
        
    def run(self):
        self.logger: _Logger = logger.bind(module='BoardSmashProcess') # type: ignore
        log_format = "{time:HH:mm:ss.SSS} | {level:<6} | {function}:{line} - {message}"
        self.logger.add(
                sink=f"./node_logs/BoardSmashProcess/BoardSmashProcess.log",
                format=log_format,
                rotation="1 day",
                retention="30 days",
                level="INFO",
                filter=lambda record: record["extra"].get("module") == "BoardSmashProcess"
            )
        self.fya_daoban_detector = YOLOv5Detector.from_config(config_det_fya_daoban)
        self.logger.info("init process")

        while True:
            if self.input_queue.qsize() == 0:
                time.sleep(0.05)
                continue            
            try:
                (img, cntr_type, spreader_h, trolley_pos, is_tall) = self.input_queue.get(timeout=0.1) 

                res_list = self.fya_daoban_detector.infer([img])[0]
                is_safety = self._detect_fya_daoban_frame(img, res_list, cntr_type, spreader_h, trolley_pos, is_tall)
                
                self.output_queue.put(is_safety, timeout=0.1)
                
                # if self.ALGL_CONFIG.DEBUG: 
                #     debug_img = copy.deepcopy(img)
                #     self._draw_detection_results(debug_img, res_list, "c22")
                #     # debug_img = cv2.resize(debug_img, (1750, 750))
                #     cv2.imwrite('./debug_img_save/side_safety/c22_board_smash_det.jpg', debug_img)

                # self.logger.info(f"{time.time()}, {res_list}, {cntr_type}, {spreader_h}, {is_tall}")

            except Empty:
                self.logger.error(traceback.format_exc())
            except Full:
                self.output_queue.get(timeout=0.05)
                self.output_queue.put(is_safety, timeout=0.05)
            except:
                self.logger.error(traceback.format_exc())
                continue
            finally:
                continue

    def _draw_detection_results(self, img, obj_lst, cam_id, small_area, big_area, cntr_type):
        """在图像上绘制检测结果"""
        try:
            # 简单的检测框绘制
            for class_id, class_name, score, p1p2, oxywh in obj_lst:
                x1, y1, x2, y2 = map(int, p1p2)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"{class_name}:{score:.2f}", (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if cam_id == 'c22':
                if cntr_type == SpreaderSizeEnum.SIZE_20.value:
                    cv2.polylines(img, [small_area], True, (0, 0, 255), 2)
                else:
                    cv2.polylines(img, [big_area], True, (0, 0, 255), 2)
            
        except Exception as e:
            self.logger.error(traceback.format_exc())

    def _detect_fya_daoban_frame(self, img, obj_lst: list, cntr_type: str, spreader_h: float, trolley_pos: float, is_tall: bool = True):
        """防压导板单帧检测逻辑（使用Worker检测结果）"""
        try:            

            # 初始化检测状态 - 默认安全，只有检测到危险时才设为不安全
            is_safety_elec = True      # 电气房侧是否安全，默认安全
            is_safety_power = True     # 动力房侧是否安全，默认安全
            is_safety = True           # 总体安全状态，默认安全
            is_frame_safety = True     # 当前帧是否安全
            cntr_angle = 0             # 获取吊具偏转角度作为集装箱偏转角度
            truck_angle = 0            # 集卡停放的偏转角度

            all_target_list = []
            long_target_list = []  # 长导板列表
            flag_list = []  # 梯子列表（corner类别）
            config_info = get_config_C22_652(is_tall)
            small_area = config_info['small_area']
            big_area = config_info['big_area']

            if self.ALGL_CONFIG.DEBUG: 
                save_dir = f'./debug_img_save/side_safety/'
                os.makedirs(save_dir, exist_ok=True)
                
                debug_img = copy.deepcopy(img)
                self._draw_detection_results(debug_img, obj_lst, "c22", small_area, big_area, cntr_type)
                # debug_img = cv2.resize(debug_img, (1750, 750))
                
                cv2.imwrite(os.path.join(save_dir, 'c22_board_smash_det.jpg'), debug_img)
            
            # 检查高度范围 - 吊具下降到某一高度区间才检测
            min_h = config_info.get('obj_h_min')
            max_h = config_info['obj_h']
            if max_h is not None and spreader_h > max_h:
                # 高度不在检测范围内时，保持默认安全状态
                self.fya_daoban_safety = True
                self.fya_daoban_safety_elec = True
                self.fya_daoban_safety_power = True
                self.fya_daoban_res_history = []     # 初始化检测结果列表
                self.logger.info(f"吊具高度太高，当前高度: {spreader_h:.1f}, 检测上限: {max_h}")
                return True
            if min_h is not None and spreader_h < min_h:
                self.fya_daoban_safety = True
                self.fya_daoban_safety_elec = True
                self.fya_daoban_safety_power = True
                self.fya_daoban_res_history = []     # 初始化检测结果列表
                self.logger.info(f"吊具高度太低，当前高度: {spreader_h:.1f}, 检测下限: {min_h}")
                return True

            # 检查检测结果是否有效
            if len(obj_lst) == 0:
                # self.logger.info("防压导板检测：没有检测到任何目标，保持默认安全状态")
                # 没有检测到目标时，保持默认安全状态
                self.fya_daoban_safety = True
                self.fya_daoban_safety_elec = True
                self.fya_daoban_safety_power = True
                return True
            
            # self.logger.info(f"防压导板检测：检测到{len(obj_lst)}个目标")
            
            # 处理检测结果
            target_h_list = []
            for class_id, class_name, score, p1p2, oxywh in obj_lst:
                x1, y1, x2, y2 = p1p2
                xo, yo, w, h = oxywh
                
                if class_name == 'target':
                    if is_point_in_mask((xo, yo), big_area):
                        all_target_list.append([x1, y1, x2, y2])
                        if cntr_type == SpreaderSizeEnum.SIZE_20.value:
                            if is_point_in_mask((xo, yo), small_area):
                                # if w > config_info['long_daoban_w']:    # 长导板
                                # if w > config_info['long_daoban_w'] and h > config_info['long_daoban_h']:
                                #     long_target_list.append([x1, y1, x2, y2])
                                if w > config_info['long_daoban_w']:
                                    target_h_list.append(h)
                                    if h > config_info['long_daoban_h']:
                                        long_target_list.append([x1, y1, x2, y2])
                        else:
                            # if w > config_info['long_daoban_w']:
                            # if w > config_info['long_daoban_w'] and h > config_info['long_daoban_h']:
                            #     long_target_list.append([x1, y1, x2, y2])
                            if w > config_info['long_daoban_w']:
                                target_h_list.append(h)
                                if h > config_info['long_daoban_h']:
                                    long_target_list.append([x1, y1, x2, y2])
                
                if class_name == 'corner':
                # if class_name == 'corner' and score > 0.5:
                    ratio = w / h
                    if 0.7 < ratio < 1.5:
                        flag_list.append([x1, y1, x2, y2])

            # print(f'len_obj_lst: {len(obj_lst)}')
            # print(f'len_all_target_list: {len(all_target_list)}')
            print(f'len_long_target_list: {len(long_target_list)}')
            print(f'len_flag_list: {len(flag_list)}')
            print(f"{target_h_list}")
            # 根据新逻辑判断电气房侧安全状态
            if len(all_target_list) <= 1:
                if len(long_target_list) == 0:
                    is_safety_elec = False
                    is_safety_power = True
                    is_frame_safety = False
                    # self.logger.info("防压导板检测：电气房侧不安全 (没有检测到长导板)")
                if len(long_target_list) == 1:
                    point1 = (long_target_list[0][0], long_target_list[0][3])
                    point2 = (long_target_list[0][2], long_target_list[0][3])
                    truck_angle = get_angle(point1, point2)
                    if cntr_type == SpreaderSizeEnum.SIZE_20.value:
                        is_safety_elec = True
                        # self.logger.info("防压导板检测：电气房侧安全 (20尺箱，检测到1个长导板)")
                    else:
                        is_safety_elec = False
                        is_safety_power = True
                        is_frame_safety = False
                        # self.logger.info("防压导板检测：电气房侧不安全 (40/45尺箱，需要至少2个长导板，检测到1个)")

            if len(all_target_list) >= 2:
                if len(long_target_list) > 0:
                    sorted_long_target = sorted(long_target_list, key=lambda x: x[0])  # 按x1升序排序
                    if cntr_type == SpreaderSizeEnum.SIZE_20.value:
                        if len(long_target_list) >= 1:
                            is_safety_elec = True
                            # self.logger.info(f"防压导板检测：电气房侧安全 (20尺箱，检测到{len(long_target_list)}个长导板)")
                    else:
                        if len(long_target_list) >= 2:
                            is_safety_elec = True
                            # self.logger.info(f"防压导板检测：电气房侧安全 (40/45尺箱，检测到{len(long_target_list)}个长导板)")
                        else:
                            is_safety_elec = False
                            is_safety_power = True
                            is_frame_safety = False
                            # self.logger.info(f"防压导板检测：电气房侧不安全 (40/45尺箱，需要至少2个长导板，检测到{len(long_target_list)}个)")
                else:
                    is_safety_elec = False
                    is_safety_power = True
                    is_frame_safety = False
                    # self.logger.info("防压导板检测：电气房侧不安全 (没有检测到长导板)")
            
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
                    # self.logger.info("防压导板检测：动力房侧不安全 (梯子检测数量异常)")
                elif len(flag_list) == 1:
                    point1 = (flag_list[0][0], flag_list[0][3])
                    point2 = (flag_list[0][2], flag_list[0][3])
                    cntr_angle = get_angle(point1, point2)
                    ladder_x = (point1[0] + point2[0]) / 2
                    ladder_y = (point1[1] + point2[1]) / 2
                elif len(flag_list) == 2:
                    ladder_x, ladder_y, cntr_angle, _ = get_center_point(flag_list, None, center_pos='down')
                
                if ladder_x > 0 and ladder_y > 0:  # 确保有有效的梯子位置
                    A, B, C = config_info['offset_param']
                    offset = A * trolley_pos**2 + B * trolley_pos + C
                    dis = target_y - ladder_y - offset

                    print(f'######## offset ########: {offset:.1f}')
                    print(f'######## dis ########: {dis:.1f}')
                    # self.logger.info(f"######## dis ########: {dis:.1f}")
                    if dis <= config_info['power_thresh']:
                        is_safety_power = True
                        self.logger.info(f"防压导板检测：动力房侧安全 (像素距离{dis:.1f} <= 阈值{config_info['power_thresh']})")
                    else:
                        is_safety_power = False
                        self.logger.info(f"防压导板检测：动力房侧不安全 (像素距离{dis:.1f} > 阈值{config_info['power_thresh']})")
                    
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
                # self.logger.info(f"防压导板检测：最近{len(self.fya_daoban_res_history)}帧中{sum(self.fya_daoban_res_history)}帧安全，总体判断为安全")
            else:
                is_safety = False
                # self.logger.info(f"防压导板检测：最近{len(self.fya_daoban_res_history)}帧中{sum(self.fya_daoban_res_history)}帧安全，总体判断为不安全")

            # 更新状态变量
            self.fya_daoban_safety_elec = is_safety_elec
            self.fya_daoban_safety_power = is_safety_power
            self.fya_daoban_safety = is_safety
            # 持续输出当前状态
            # self.logger.info(f"防压导板当前检测高度: (hoist_height={spreader_h:.2f}m)")
            self.logger.info(f"防压导板当前帧检测结果 - 电气房侧:{'安全' if is_safety_elec else '不安全'}, 动力房侧:{'安全' if is_safety_power else '不安全'}, 角度差:{delta_angle:.2f}°, 当前帧:{'安全' if is_frame_safety else '不安全'}, 上报检测结果 : {'安全' if is_safety else '不安全'}")
            
            # 只在状态变化时输出警告并上报
            if self.fya_daoban_prev_safety != is_safety:
                # if is_safety:
                #     self.logger.warning("防压导板检测：状态从危险变为安全！")
                # else:
                #     self.logger.warning("防压导板检测：检测到压导板危险！")
                self.fya_daoban_prev_safety = is_safety
                # 状态变化时立即上报
            
            return is_safety

        except Exception as e:
            self.logger.error(f"防压导板检测错误: {traceback.format_exc()}")
