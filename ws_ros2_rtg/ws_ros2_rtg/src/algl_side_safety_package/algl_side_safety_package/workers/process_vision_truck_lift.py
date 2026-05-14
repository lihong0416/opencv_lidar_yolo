import cv2
import time
import os
import numpy as np
import traceback
from queue import Empty, Full
from multiprocessing import Queue, Process
from collections import defaultdict
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
from algorithms_package.configs import config_det_truck_lift
from algorithms_package.algl_utils.config_util import get_algl_config
from loguru import logger
from loguru._logger import Logger as _Logger
from filterpy.kalman import KalmanFilter


# ==================== SORT 跟踪器相关代码 ====================
def linear_assignment(cost_matrix):
    try:
        import lap
        _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
        return np.array([[y[i], i] for i in x if i >= 0])
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))


def iou_batch(bb_test, bb_gt):
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)
    
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    o = wh / ((bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
              + (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1]) - wh)
    return o


def convert_bbox_to_z(bbox):
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.
    y = bbox[1] + h / 2.
    s = w * h
    r = w / float(h)
    return np.array([x, y, s, r]).reshape((4, 1))


def convert_x_to_bbox(x, score=None):
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    if score is None:
        return np.array([x[0] - w / 2., x[1] - h / 2., x[0] + w / 2., x[1] + h / 2.]).reshape((1, 4))
    else:
        return np.array([x[0] - w / 2., x[1] - h / 2., x[0] + w / 2., x[1] + h / 2., score]).reshape((1, 5))


class KalmanBoxTracker(object):
    count = 0

    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([[1, 0, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0, 1],
                              [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0],
                              [0, 0, 0, 0, 0, 0, 1]])
        self.kf.H = np.array([[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0],
                              [0, 0, 0, 1, 0, 0, 0]])

        self.kf.R[2:, 2:] *= 10.
        self.kf.P[4:, 4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1, -1] *= 0.5
        self.kf.Q[4:, 4:] *= 0.5

        self.kf.x[:4] = convert_bbox_to_z(bbox)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.centroidarr = []
        CX = (bbox[0] + bbox[2]) // 2
        CY = (bbox[1] + bbox[3]) // 2
        self.centroidarr.append((CX, CY))
        self.detclass = bbox[5]

    def update(self, bbox):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))
        self.detclass = bbox[5]
        CX = (bbox[0] + bbox[2]) // 2
        CY = (bbox[1] + bbox[3]) // 2
        self.centroidarr.append((CX, CY))

    def predict(self):
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(convert_x_to_bbox(self.kf.x))
        return self.history[-1]

    def get_state(self):
        arr_detclass = np.expand_dims(np.array([self.detclass]), 0)
        arr_u_dot = np.expand_dims(self.kf.x[4], 0)
        arr_v_dot = np.expand_dims(self.kf.x[5], 0)
        arr_s_dot = np.expand_dims(self.kf.x[6], 0)
        return np.concatenate((convert_x_to_bbox(self.kf.x), arr_detclass, arr_u_dot, arr_v_dot, arr_s_dot), axis=1)


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)

    iou_matrix = iou_batch(detections, trackers)

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = linear_assignment(-iou_matrix)
    else:
        matched_indices = np.empty(shape=(0, 2))

    unmatched_detections = []
    for d, det in enumerate(detections):
        if d not in matched_indices[:, 0]:
            unmatched_detections.append(d)

    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)

    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))

    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


class Sort(object):
    def __init__(self, max_age=5, min_hits=2, iou_threshold=0.2):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def reset(self):
        """重置跟踪器状态"""
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0

    def getTrackers(self):
        return self.trackers

    def update(self, dets=np.empty((0, 6))):
        self.frame_count += 1

        trks = np.zeros((len(self.trackers), 6))
        to_del = []
        ret = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0, 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(dets, trks, self.iou_threshold)

        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :])

        for i in unmatched_dets:
            trk = KalmanBoxTracker(np.hstack((dets[i, :], np.array([0]))))
            self.trackers.append(trk)

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d, [trk.id + 1])).reshape(1, -1))
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 6))


# ==================== 视觉防吊起检测进程 ====================
class VisionTruckLiftProcess(Process):
    """
    视觉防吊起检测进程
    - 使用YOLO检测 guide/lock_button 类别
    - 使用SORT跟踪器追踪目标
    - 判断目标y轴移动距离是否超过阈值 (< -30px 或 > 70px)
    """
    # 需要追踪的目标类别名称
    # 追踪所有检测到的目标来计算位移，判断防吊起风险
    # 设为 None 表示追踪所有类别
    TARGET_CLASSES = ["outside_guide", "lock_body", "outside_guide_lock"]  
    # y轴移动距离阈值 (像素)
    Y_MOVE_THRESHOLD_DOWN = -30  # 向下移动超过30像素
    Y_MOVE_THRESHOLD_UP = 130     # 向上移动超过70像素
    
    # 相机 device_id -> 相机名称映射
    CAMERA_NAME_MAP = {
        25: "C14",
        26: "C15",
        27: "C16",
        28: "C17",
    }

    def __init__(self, input_queue: Queue, vision_res_queue: Queue):
        super().__init__(daemon=True)
        self.ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
        self.input_queue = input_queue
        self.vision_res_queue = vision_res_queue
        self.debug_save_path: str = "./debug_img_save/side_safety"

    def run(self):
        self.logger: _Logger = logger.bind(module='VisionTruckLiftProcess')  # type: ignore
        log_format = "{time:HH:mm:ss.SSS} | {level:<6} | {function}:{line} - {message}"
        self.logger.add(
            sink=f"./node_logs/VisionTruckLiftProcess/VisionTruckLiftProcess.log",
            format=log_format,
            rotation="1 day",
            retention="30 days",
            level="INFO",
            filter=lambda record: record["extra"].get("module") == "VisionTruckLiftProcess"
        )
        
        # 从配置读取是否保存debug图
        self.is_save_debug: bool = self.ALGL_CONFIG.DEBUG
        self.logger.info(f"Debug存图模式: {self.is_save_debug}")
        
        # 初始化YOLO检测器
        self.detector = YOLOv5Detector.from_config(config_det_truck_lift)
        self.logger.info(f"视觉防吊起检测器初始化完成，类别: {self.detector._classes}")
        
        # 初始化SORT跟踪器 (为每个相机创建独立的跟踪器)
        self.sort_trackers = {
            25: Sort(max_age=5, min_hits=2, iou_threshold=0.2),
            26: Sort(max_age=5, min_hits=2, iou_threshold=0.2),
            27: Sort(max_age=5, min_hits=2, iou_threshold=0.2),
            28: Sort(max_age=5, min_hits=2, iou_threshold=0.2),
        }
        
        # 存储跟踪对象的历史位置 {camera_id: {track_id: [(x, y, dis, y_min, y_max, class_name), ...]}}
        self.track_history = {
            25: defaultdict(list),
            26: defaultdict(list),
            27: defaultdict(list),
            28: defaultdict(list),
        }
        
        # 记录目标类别
        if self.TARGET_CLASSES is None:
            self.logger.info("目标类别: 追踪所有类别")
        else:
            self.logger.info(f"目标类别: {self.TARGET_CLASSES}")
        
        while True:
            try:
                if self.input_queue.qsize() == 0:
                    time.sleep(0.02)
                    continue

                # 从队列获取数据: (camera_id, img, is_reset)
                data = self.input_queue.get(timeout=0.05)
                
                if len(data) == 3:
                    camera_id, img, is_reset = data
                    
                    # 如果是重置信号，清空跟踪器状态并返回日志
                    if is_reset:
                        self._reset_tracker_and_log(camera_id)
                        continue
                else:
                    camera_id, img = data
                
                # 检查相机ID是否有效
                if camera_id not in self.sort_trackers:
                    self.logger.warning(f"收到无效的相机ID: {camera_id}，跳过")
                    continue
                
                # 执行检测和追踪
                lifted, track_info = self._detect_and_track(camera_id, img)
                
                # 发送结果到输出队列
                if self.vision_res_queue.qsize() >= 4:
                    self.vision_res_queue.get(timeout=0.05)
                self.vision_res_queue.put((camera_id, lifted, track_info), timeout=0.05)
                
            except Empty:
                pass
            except Full:
                pass
            except Exception:
                self.logger.error(traceback.format_exc())

    def _detect_and_track(self, camera_id: int, img: np.ndarray) -> tuple:
        """
        执行检测和追踪
        
        Returns:
            lifted: int, 0=未分离(有防吊起风险), 1=分离(安全)
            track_info: dict, 追踪信息
        """
        lifted = 1  # 默认安全
        track_info = {
            "triggered_ids": [],  # 触发防吊起的track_id列表
            "all_tracks": {}      # 所有追踪信息
        }
        
        # Debug可视化：复制图像用于绘制
        debug_img = img.copy() if self.is_save_debug else None
        
        # 颜色映射 (BGR格式) - 使用模型实际的类别名称
        color_map = {
            'guide': (0, 255, 0),        # 绿色 - 外集卡导板
            'lock_button': (0, 0, 255),  # 红色 - 外集卡锁头
            'keyhole': (255, 0, 0),      # 蓝色 - 锁孔
        }
        default_color = (255, 255, 255)  # 白色
        
        # 执行YOLO推理 - 使用 infer 方法
        # 返回格式: [(class_id, class_name, score, (x1, y1, x2, y2), (xo, yo, w, h)), ...]
        obj_list = self.detector.infer([img])[0]
        
        # 获取相机名称用于日志
        camera_name = self.CAMERA_NAME_MAP.get(camera_id, f"C{camera_id}")
        
        # 转换检测结果为追踪器输入格式
        dets_to_sort = np.empty((0, 6))
        if len(obj_list) > 0:
            # 记录检测到的所有目标
            all_classes = [item[1] for item in obj_list]
            
            for class_id, class_name, score, p1p2, oxywh in obj_list:
                # TARGET_CLASSES 为 None 时追踪所有类别，否则只追踪目标类别
                if self.TARGET_CLASSES is None or class_name in self.TARGET_CLASSES:
                    x1, y1, x2, y2 = p1p2
                    dets_to_sort = np.vstack((dets_to_sort, np.array([x1, y1, x2, y2, score, class_id], dtype=np.float64)))
        
        # 更新SORT跟踪器
        sort_tracker = self.sort_trackers[camera_id]
        tracked_dets = sort_tracker.update(dets_to_sort)
        
        # 处理跟踪结果
        if len(tracked_dets) > 0:
            bbox_xyxy = tracked_dets[:, :4]
            identities = tracked_dets[:, 8]
            categories = tracked_dets[:, 4]
            
            for i in range(len(tracked_dets)):
                x1, y1, x2, y2 = bbox_xyxy[i]
                class_id = int(categories[i])
                track_id = int(identities[i])
                class_name = self.detector.get_class_name(class_id)
                
                xo = (x1 + x2) / 2
                yo = (y1 + y2) / 2
                
                track_history = self.track_history[camera_id]
                
                if track_id not in track_history:
                    dis, y_min, y_max = 0, yo, yo
                    # 首次检测到该目标，记录起始位置（不再输出log）
                else:
                    x0, y0, _, _, _, _ = track_history[track_id][0]
                    _, _, _, y_min, y_max, _ = track_history[track_id][-1]
                    dis = y0 - yo  # 计算从起始位置的位移 (正=向上, 负=向下)
                    if yo > y_max:
                        y_max = yo
                    if yo < y_min:
                        y_min = yo
                
                track_history[track_id].append([int(xo), int(yo), dis, y_min, y_max, class_name])
                
                # Debug绘制：在图像上绘制检测框和追踪信息
                if debug_img is not None:
                    color = color_map.get(class_name, default_color)
                    x1_int, y1_int, x2_int, y2_int = int(x1), int(y1), int(x2), int(y2)
                    
                    # 绘制边界框
                    cv2.rectangle(debug_img, (x1_int, y1_int), (x2_int, y2_int), color, 2)
                    
                    # 绘制追踪信息文字
                    label1 = f"{class_name} ID:{track_id}"
                    label2 = f"dis:{dis:.1f}px"
                    label3 = f"Y:[{y_min:.0f},{y_max:.0f}]"
                    
                    # 文字背景
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.6
                    thickness = 2
                    
                    # 第一行：类别和ID
                    (tw1, th1), _ = cv2.getTextSize(label1, font, font_scale, thickness)
                    cv2.rectangle(debug_img, (x1_int, y1_int - th1 - 10), (x1_int + tw1, y1_int), color, -1)
                    cv2.putText(debug_img, label1, (x1_int, y1_int - 5), font, font_scale, (0, 0, 0), thickness)
                    
                    # 第二行：位移
                    # 位移超过阈值时用红色高亮
                    dis_color = (0, 0, 255) if (dis < self.Y_MOVE_THRESHOLD_DOWN or dis > self.Y_MOVE_THRESHOLD_UP) else color
                    cv2.putText(debug_img, label2, (int(xo), int(yo) - 10), font, font_scale, dis_color, thickness)
                    
                    # 第三行：Y范围
                    cv2.putText(debug_img, label3, (int(xo), int(yo) + 20), font, font_scale, color, thickness)
                    
                    # 绘制中心点
                    cv2.circle(debug_img, (int(xo), int(yo)), 5, color, -1)
                
                # 检查是否触发防吊起条件
                # dis < -30 (向下移动超过30像素) 或 dis > 70 (向上移动超过70像素)
                if dis < self.Y_MOVE_THRESHOLD_DOWN or dis > self.Y_MOVE_THRESHOLD_UP:
                    lifted = 0  # 有防吊起风险
                    track_info["triggered_ids"].append({
                        "track_id": track_id,
                        "class_id": class_id,
                        "class_name": class_name,
                        "displacement": dis,
                        "current_pos": (int(xo), int(yo)),
                        "y_range": (y_min, y_max)
                    })
                    self.logger.warning(
                        f"[{camera_name}] ⚠️ 防吊起触发! ID:{track_id} {class_name} "
                        f"位移:{dis:.1f}px (阈值:{self.Y_MOVE_THRESHOLD_DOWN}~{self.Y_MOVE_THRESHOLD_UP})"
                    )
                
                # 记录所有追踪信息
                track_info["all_tracks"][track_id] = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "displacement": dis,
                    "current_pos": (int(xo), int(yo)),
                    "y_range": (y_min, y_max)
                }
        
        # 保存Debug图像 (debug模式下每帧都保存)
        if debug_img is not None:
            self._save_debug_image(camera_id, debug_img, lifted, len(tracked_dets))
        
        return lifted, track_info
    
    def _save_debug_image(self, camera_id: int, img: np.ndarray, lifted: int, track_count: int):
        """保存Debug图像（覆盖模式，固定文件名）
        
        Args:
            camera_id: 相机设备ID (25/28)
            img: 图像数据
            lifted: 检测状态 0=有风险 1=安全
            track_count: 跟踪目标数量
        """
        try:
            save_dir = self.debug_save_path
            os.makedirs(save_dir, exist_ok=True)
            
            # 获取相机名称 (C14/C17)
            camera_name = self.CAMERA_NAME_MAP.get(camera_id, f"C{camera_id}")
            
            time_str = time.strftime("%Y%m%d_%H%M%S")
            time_ms = str(time.time_ns())[10:13]
            status = "RISK" if lifted == 0 else "SAFE"
            
            # 固定文件名，覆盖保存（避免帧率太高产生大量文件）
            filename = f"{camera_name}_vision_lift.jpg"
            filepath = os.path.join(save_dir, filename)
            
            # 在图像右上角添加状态标识（左上角已有原始时间）
            h, w = img.shape[:2]
            status_color = (0, 0, 255) if lifted == 0 else (0, 255, 0)
            
            # 右上角位置计算
            font = cv2.FONT_HERSHEY_SIMPLEX
            right_margin = 10
            
            # 状态信息（右上角）
            status_text = f"STATUS: {status}"
            (tw, th), _ = cv2.getTextSize(status_text, font, 1.0, 2)
            cv2.putText(img, status_text, (w - tw - right_margin, 30), font, 1.0, status_color, 2)
            
            # 相机名称
            camera_text = f"Camera: {camera_name}"
            (tw, th), _ = cv2.getTextSize(camera_text, font, 0.8, 2)
            cv2.putText(img, camera_text, (w - tw - right_margin, 60), font, 0.8, (255, 255, 255), 2)
            
            # 追踪数量
            track_text = f"Tracks: {track_count}"
            (tw, th), _ = cv2.getTextSize(track_text, font, 0.6, 1)
            cv2.putText(img, track_text, (w - tw - right_margin, 90), font, 0.6, (255, 255, 255), 1)
            
            # 时间戳
            time_text = f"{time_str}.{time_ms}"
            (tw, th), _ = cv2.getTextSize(time_text, font, 0.6, 1)
            cv2.putText(img, time_text, (w - tw - right_margin, 120), font, 0.6, (255, 255, 255), 1)
            
            cv2.imwrite(filepath, img)
        except Exception as e:
            self.logger.error(f"保存Debug图像失败: {e}")

    def _reset_tracker_and_log(self, camera_id: int):
        """
        重置跟踪器状态并记录日志
        """
        if camera_id not in self.track_history:
            self.logger.warning(f"收到无效的相机ID重置请求: {camera_id}，跳过")
            return
        
        # 获取相机名称
        camera_name = self.CAMERA_NAME_MAP.get(camera_id, f"C{camera_id}")
        track_history = self.track_history[camera_id]
        
        if len(track_history) > 0:
            self.logger.info(f"[{camera_name}] 退出检测条件，记录追踪历史:")
            for track_id, history in track_history.items():
                if len(history) > 0:
                    start = history[0]
                    end = history[-1]
                    class_name = end[5]  # 现在直接存储的是 class_name
                    self.logger.info(
                        f"  ID:{track_id} 类别:{class_name} "
                        f"开始:({start[0]}, {start[1]}) "
                        f"结束:({end[0]}, {end[1]}) "
                        f"Y范围:({end[3]:.0f}, {end[4]:.0f}) "
                        f"位移:{end[2]:.1f}px"
                    )
        
        # 清空跟踪器状态
        self.sort_trackers[camera_id].reset()
        self.track_history[camera_id] = defaultdict(list)
        self.logger.info(f"[{camera_name}] 跟踪器已重置")

    def get_track_summary(self, camera_id: int) -> dict:
        """获取指定相机的追踪摘要"""
        if camera_id not in self.track_history:
            return {}
        
        track_history = self.track_history[camera_id]
        summary = {}
        
        for track_id, history in track_history.items():
            if len(history) > 0:
                start = history[0]
                end = history[-1]
                class_name = end[5]  # 现在直接存储的是 class_name
                summary[track_id] = {
                    "class_name": class_name,
                    "start_pos": (start[0], start[1]),
                    "end_pos": (end[0], end[1]),
                    "y_range": (end[3], end[4]),
                    "displacement": end[2]
                }
        
        return summary
