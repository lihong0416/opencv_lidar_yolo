
from rtg_common_package.action_util import OnnxDetectionResult
from loguru._logger import Logger as _Logger
from algorithms_package.configs.algl_config_base import AlglStackLandDetectConfig


class CameraService:
    def __init__(self, device_name_map: dict[int, str], config: AlglStackLandDetectConfig, logger: _Logger):
        self.device_name_map: dict[int, str] = device_name_map
        self.config = config
        self.logger: _Logger = logger
        self.cam2pos: dict[str, str] = config.CAM_2_POS

    def get_device_name(self, device_id: int) -> str:
        return self.device_name_map.get(device_id, f"Unknown({device_id})")
    
    def land_box_process_v1(self, result: OnnxDetectionResult, spreader_20_tag=True):
        """根据检测结果返回开底角点坐标，v1版本的模型只有一个类别，输出是根据相机ID筛选后的角点坐标"""
        lane_res_lst = []
        cam_id = str(result.device_id)
        for class_id, score, (x1, y1, x2, y2) in zip(result.class_ids, result.scores, result.bboxes):
            # {0: 'box_lane', 1: 'locks', 2: 'target'}
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            lane_res_lst.append([cx, cy, x2 - x1, y2 - y1, score])

        # 筛选逻辑
        # 根据camera_id , 确定返回哪个角点 ， 如C7则对应左上 ， C4对应左下；
        # 根据筛选出来的角点与集装箱角点的像素距离 ， 判断是否返回结果
        # 不再判断box_lane的检出个数
        line_corner = tuple([])
        if len(lane_res_lst) == 0:
            return line_corner 

        target_pos = self.cam2pos.get(cam_id, None)
        if target_pos is None:
            return tuple([])
        
        up_corner_x, up_corner_y= self.config.LINE_DETECT_CONFIG.OFFSET_CONFIG[target_pos]
        distance_threshold = self.config.LINE_DETECT_CONFIG.DISTANCE_THRESHOLD # 开底粗定位的最大误差（pixel）
        distance_min = float('inf')
        
        if target_pos == 'LU':
            corner_list = []
            for i in range(len(lane_res_lst)):
                corner_list.append((lane_res_lst[i][0] - lane_res_lst[i][2]/2 , lane_res_lst[i][1] - lane_res_lst[i][3]/2))

            for j in range(len(corner_list)):
                x , y = corner_list[j]
                distance_now = (up_corner_x - x) * (up_corner_x - x) + (up_corner_y - y) * (up_corner_y - y )
                if distance_now < distance_threshold * distance_threshold and distance_now < distance_min:
                    distance_min = distance_now
                    line_corner = tuple([int(x), int(y)])
        elif target_pos == 'LD':
            corner_list = []
            for i in range(len(lane_res_lst)):
                corner_list.append((lane_res_lst[i][0] - lane_res_lst[i][2] / 2 , lane_res_lst[i][1] + lane_res_lst[i][3] / 2))

            for j in range(len(corner_list)):
                x, y = corner_list[j]
                distance_now = (up_corner_x - x) * (up_corner_x - x) + (up_corner_y - y) * (up_corner_y - y)
                if distance_now < distance_threshold * distance_threshold and distance_now < distance_min:
                    distance_min = distance_now
                    line_corner = tuple([int(x), int(y)])
        elif target_pos == 'RU':
            corner_list = []
            for i in range(len(lane_res_lst)):
                corner_list.append((lane_res_lst[i][0] + lane_res_lst[i][2] / 2, lane_res_lst[i][1] - lane_res_lst[i][3] / 2))
            
            for j in range(len(corner_list)):
                x, y = corner_list[j]
                distance_now = (up_corner_x - x) * (up_corner_x - x) + (up_corner_y - y) * (up_corner_y - y)
                if distance_now < distance_threshold * distance_threshold and distance_now < distance_min:
                    distance_min = distance_now
                    line_corner = tuple([int(x), int(y)])

        elif target_pos == 'RD':
            corner_list = []
            for i in range(len(lane_res_lst)):
                corner_list.append((lane_res_lst[i][0] + lane_res_lst[i][2] / 2, lane_res_lst[i][1] + lane_res_lst[i][3] / 2))

            for j in range(len(corner_list)):
                x, y = corner_list[j]
                distance_now = (up_corner_x - x) * (up_corner_x - x) + (up_corner_y - y) * (up_corner_y - y)
                if distance_now < distance_threshold * distance_threshold and distance_now < distance_min:
                    distance_min = distance_now
                    line_corner = tuple([int(x), int(y)])

        if line_corner is None:
            line_corner = tuple([])

        return line_corner

    def land_box_process_v1_1(self, result: OnnxDetectionResult, spreader_20_tag=True): 
        """land_box_process_v1的升级版本，模型更新为了四分类"""
        cam_id = str(result.device_id)
        # 获取当前相机需要的角点方位和对应的 YOLO 类别 ID
        target_pos = self.cam2pos.get(cam_id, None)
        if target_pos is None:
            return tuple([])

        # YOLO 类别映射
        LABEL_TO_ID = {"LD": 0, "RD": 1, "RU": 2, "LU": 3}
        target_id = LABEL_TO_ID.get(target_pos)

        # 获取对应的固定参考坐标
        ref_x, ref_y = self.config.LINE_DETECT_CONFIG.OFFSET_CONFIG[target_pos]
        # 开底粗定位的最大误差（pixel）
        distance_threshold = self.config.LINE_DETECT_CONFIG.DISTANCE_THRESHOLD    
        distance_min = float('inf')
        
        line_corner = None

        # 遍历所有检测框
        for class_id, score, (x1, y1, x2, y2) in zip(result.class_ids, result.scores, result.bboxes):
            self.logger.debug(f"land_box_process, device={self.get_device_name(result.device_id)} - Detected class_id: {class_id}, score: {score:.2f}, bbox: ({x1}, {y1}, {x2}, {y2}), tart_id: {target_id}, target_pos: {target_pos}")
            # 第一重判断：只处理 YOLO 分类类别匹配的框
            if int(class_id) == target_id:
                # 提取对应的角点坐标
                if target_pos == 'LU':
                    x, y = x1, y1
                elif target_pos == 'LD':
                    x, y = x1, y2
                elif target_pos == 'RU':
                    x, y = x2, y1
                elif target_pos == 'RD':
                    x, y = x2, y2
                else:
                    continue
                    
                # 第二重判断：计算与固定像素点的距离平方
                distance_now = (ref_x - x) ** 2 + (ref_y - y) ** 2
           
                # 判断是否在阈值范围内，且保留距离固定点最近的那一个
                if distance_now < distance_threshold ** 2 and distance_now < distance_min:
                    distance_min = distance_now
                    line_corner = (int(x), int(y))

        if line_corner is None:
            line_corner = tuple([])

        return line_corner

    def pick_box_process(self, result: OnnxDetectionResult, spreader_20_tag=True) -> tuple:

        lock_res_lst = []
        cam_id = str(result.device_id)
        for class_id, score, (x1, y1, x2, y2) in zip(result.class_ids, result.scores, result.bboxes):
            # {0: 'box_lane', 1: 'locks', 2: 'target'}
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            lock_res_lst.append([cx, cy, x2 - x1, y2 - y1, score])

        if len(lock_res_lst) == 0 :
            return ()

        # TODO 识别超过一个锁孔时，使用别的判断逻辑而不是置信度排序
        if self.cam2pos[cam_id] == 'LU':
            # 锁孔置信度从大到小排序
            if len(lock_res_lst) > 0:
                up_corner_x, up_corner_y= self.config.LINE_DETECT_CONFIG.OFFSET_CONFIG["LU"]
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
                up_corner_x, up_corner_y= self.config.LINE_DETECT_CONFIG.OFFSET_CONFIG["LD"]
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
                up_corner_x, up_corner_y= self.config.LINE_DETECT_CONFIG.OFFSET_CONFIG["RU"]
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
                up_corner_x, up_corner_y= self.config.LINE_DETECT_CONFIG.OFFSET_CONFIG["RD"]
                sorted_lock_res_lst = sorted(lock_res_lst, 
                        key=lambda it: (it[0] - up_corner_x) ** 2 + (it[1] - up_corner_y) ** 2)
                # sorted_lock_res_lst = sorted(lock_res_lst, key=lambda x: x[4], reverse=True)
                lock_pos = sorted_lock_res_lst[0]
                lock_corner_x = int(lock_pos[0] + (lock_pos[2] / 2))
                lock_corner_y = int(lock_pos[1] + (lock_pos[3] / 2))
                lock_corner = tuple([lock_corner_x, lock_corner_y])

        if lock_corner is None:
            lock_corner = tuple([])

        return lock_corner

    def kpts_process_crop(self, result: OnnxDetectionResult, crop_x1, crop_y1):
        # TODO 一些结果筛选
        line_corner = tuple([])
        lock_corner = tuple([])
        up_corner = tuple([])
        down_corner = tuple([])

        cam_id = str(result.device_id)

        if len(result.keypoints) == 0:
            return line_corner, lock_corner, up_corner, down_corner
        
        keypoints = result.keypoints[0] # 仅处理第一个目标
        if len(keypoints) > 3:  # 置信度高的才认为是下层集装箱角点
            up_corner_x, up_corner_y= self.config.LINE_DETECT_CONFIG.OFFSET_CONFIG[self.cam2pos[cam_id]]
            distance_max = float('inf')
            distance_threshold = 150       
            distance = (int(keypoints[3][0]) + crop_x1 - up_corner_x)**2 + (int(keypoints[3][1]) + crop_y1 - up_corner_y)**2 
            if (keypoints[3][2] > 0.5) and (distance < distance_threshold**2) and (distance < distance_max):
                down_corner = tuple(
                    [int(keypoints[3][0]) + crop_x1, int(keypoints[3][1]) + crop_y1])

        lock_corner = down_corner

        return line_corner, lock_corner, up_corner, down_corner
        