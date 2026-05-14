from algl_truck_detect_package.data_objects import (
    TruckPartPosition,
    GuidState,
    TruckGuidResult,
    TruckLoadState,
    TruckDetectResult,
)
from algl_truck_detect_package.utils.common_util import get_guid_on_position_distance, filter_model_res_conf, get_filtered_lock_btn_and_cntr_size
from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig
from rtg_algorithm_interfaces.msg import GuidTask
import os
import math
import logging
from logging.handlers import TimedRotatingFileHandler
import re

# ====================自定义日志设置====================
os.makedirs("/home/dnt/ws_ros2_rtg/node_logs/algl_truck_detect_node/", exist_ok=True)
log_filename = '/home/dnt/ws_ros2_rtg/node_logs/algl_truck_detect_node/truckGuid_tmp_debug.log'
# 1. 获取并设置 Logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
# 防止在某些环境中被重复导入导致重复添加 handler
if not logger.handlers:
    # 2. 创建 TimedRotatingFileHandler
    # when='midnight' 表示每天午夜进行轮转
    # interval=1 表示每 1 天轮转一次
    # backupCount=30 表示保留最近 30 份日志（防止磁盘占满，如果想永久保留可设为 0）
    handler = TimedRotatingFileHandler(
        filename=log_filename,
        when='midnight',
        interval=1,
        backupCount=30, 
        encoding='utf-8'
    )

    # 3. 自定义轮转后的文件名后缀，使其匹配你的格式需求
    # 默认后缀是 %Y-%m-%d，这里我们加上时分秒以匹配你想要的类似 2026-03-16_10-44-28 的格式
    handler.suffix = "%Y-%m-%d_%H-%M-%S.log"
    # 为了让 backupCount 能正确识别并清理过期文件，需要设置对应的正则表达式
    handler.extMatch = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.log$")

    # 4. 设置日志输出格式
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)

    # 5. 绑定 Handler
    logger.addHandler(handler)
    # 注意：为了避免根 logger 仍然输出到控制台或使用默认配置，确保此处只用了自定义的 logger

class TruckGuidService:
    def __init__(self, cid: str, config: AlglTruckDetectConfig) -> None:
        self.last_part_move_x: dict[str, int] = {
            "car_board": 0,
            "outside_car_board": 0,
            "_20_cntr": 0,
            "huge_cntr": 0,
        }
        self.cid = cid
        self.offset_params = config.OFFSET_PARAMS
        self.center_params = config.CENTER_PARAMS
        self.pick_center_params = config.PICK_CENTER_PARAMS # 抓箱新增
        self.camera_guide_ep = config.CAMERA_GUIDE_EP

    def set_guid_res(
        self,
        primary_truck: TruckPartPosition,
        guid_res: TruckGuidResult,
        guid_task: GuidTask,
        det_res: TruckDetectResult,
    ):
        truck_dir = det_res.truck_direction.result
        if truck_dir == "none":
            guid_res.set_err()
            print(f"{self.cid} rec res has no truck_direction")
            return

        self._set_guid_center(guid_res, primary_truck, guid_task, truck_dir)
        self._set_guid_params(guid_res, guid_task)
        # 注意：这里的 guid_state 只代表“这一帧这一摄像头”的状态
        self._set_guid_state(guid_res, guid_task)
        #==========测试用===========
        if self.cid == "38":
            logger.info(f'[guid_res]:{guid_res}')
        # ========================

        print('===========================================')
        print(self.cid, guid_res)

    def _set_guid_state(
        self,
        guid_res: TruckGuidResult,
        guid_task: GuidTask,
    ) -> None:
        if not guid_res.guid_center:
            guid_res.set_err()
            return

        guid_res.is_on_position = guid_res.truck_distance <= get_guid_on_position_distance(guid_task)
        guid_res.guid_state = GuidState.GUID_POSITION if guid_res.is_on_position else GuidState.GUIDING

    def _set_guid_params(self, guid_res: TruckGuidResult, guid_task: GuidTask):
        """
        集卡需要移动的方向 1=到位 2=向左 3=向右 0=不在视野中
        """
        params = self.center_params
        cam = self.cid

        # 653、654、655抓箱使用新标定，测试用
        if guid_task.pick_or_drop == 1 and os.environ.get("rtg_code") in {"653", "654", "655"}:
            params = self.pick_center_params

        if not guid_res.guid_center:
            guid_res.standard_center = [0, 0]
            return

        c_x, c_y = guid_res.guid_center
        guid_c = params[cam]["guid_c"]
        trolley_c = params[cam]["trolley_c"]
        guid_res.standard_center = [guid_c, trolley_c]
        if c_x < guid_c:
            guid_res.truck_move_direction = 3  # =移动方向：向右
        elif c_x > guid_c:
            guid_res.truck_move_direction = 2  # =移动方向：向左
        else:
            guid_res.truck_move_direction = 1  #

        action = "pick" if guid_task.pick_or_drop == 1 else "drop"

        x_cam_ep = self.camera_guide_ep[self.cid][action][0]
        y_cam_ep = self.camera_guide_ep[self.cid][action][1]
        guid_res.truck_distance = 0.01 * x_cam_ep * abs(c_x - guid_c)
        # 车道中心是0.4 + 偏移量
        guid_res.car_target_y = 0.4 - 0.01 * y_cam_ep * (c_y - trolley_c)

    def _set_guid_center(
        self, guid_res: TruckGuidResult, primary_truck: TruckPartPosition, guid_task: GuidTask, truck_dir: str
    ) -> None:
        size = guid_task.cntr_size
        action = "pick" if guid_task.pick_or_drop == 1 else "drop"
        truck_type = guid_task.truck_type.lower()  # itk / otk
        pos = guid_task.truck_pos.lower()  # front / center / rear

        func_name = f"_{truck_type}_{action}_{truck_dir}_{pos}"
        # print(func_name)
        func = getattr(self, func_name, None)
        guid_res.guid_center = func(self.cid, primary_truck, str(size)) if func is not None else []

    def _get_line_intersection(self, p1: tuple | list, p2: tuple | list, p3: tuple | list, p4: tuple | list) -> list | None:
        """
        计算两条线段 (p1-p2 和 p3-p4) 的所在直线的交点。
        输入: 4个点坐标，格式为 (x, y) 或 [x, y]
        输出: 交点坐标 [x, y]，若两条线平行则返回 None
        """
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4
        
        denom = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)
        if denom == 0:
            return None
            
        ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / denom
        
        # 计算交点坐标 (移除了强转 int，保留浮点数以提升中心点计算的精度)
        intersect_x = x1 + ua * (x2 - x1)
        intersect_y = y1 + ua * (y2 - y1)
        
        # 返回 list 格式
        return [intersect_x, intersect_y]

    def _cal_lock_center(self, lock_buttons: list) -> list | None:
        """
        根据检测到的锁孔数量降级计算集装箱中心坐标。
	        输入：lock_buttons 列表，元素需包含 xywh 属性 (xywh[0]为中心x, xywh[1]为中心y)
        输出：[center_x, center_y] 或 None
        """
        if not lock_buttons:
            return None
            
        # 取前 4 个锁孔（防误报直接截断）
        valid_locks = lock_buttons[:4]
        
        # 直接从 xywh 中提取中心点，替代原来的 (x1+x2)/2 计算方式
        points = [(lock.xywh[0], lock.xywh[1]) for lock in valid_locks]

        if not points:
            return None

        # 4 个点：计算对角线交点
        if len(points) == 4:
            pts_y = sorted(points, key=lambda p: p[1])
            top   = sorted(pts_y[:2], key=lambda p: p[0])
            bot   = sorted(pts_y[2:], key=lambda p: p[0])
            tl, tr = top[0], top[1]
            bl, br = bot[0], bot[1]
            # 注意：这里调用了原有的 self._get_line_intersection 方法，请确保该方法在类中存在
            cp = self._get_line_intersection(tl, br, tr, bl)
            return [cp[0], cp[1]] if cp else None

        # 3 个点：寻找距离最远的两个点，取其中点作为估算中心
        if len(points) == 3:
            max_d, pair = 0, (points[0], points[1])
            for i in range(3):
                for j in range(i + 1, 3):
                    d = math.hypot(points[i][0] - points[j][0],
                                   points[i][1] - points[j][1])
                    if d > max_d:
                        max_d, pair = d, (points[i], points[j])
            cp = ((pair[0][0] + pair[1][0]) / 2.0,
                  (pair[0][1] + pair[1][1]) / 2.0)
            return [cp[0], cp[1]]

        # 2 个点：直接取两点中点
        if len(points) == 2:
            p1, p2 = points
            cp = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
            return [cp[0], cp[1]]

        # # 1 个点：直接返回该点坐标
        # if len(points) == 1:
        #     return [points[0][0], points[0][1]]

        return None

    def _group_and_cal_lock_centers(self, lock_buttons: list) -> tuple[list | None, list | None]:
        """
        输入: lock_buttons (list[TruckModelResult])
        输出: (front_lock_center, rear_lock_center) 格式皆为 [cx, cy] 或 None
        """
        if not lock_buttons:
            return None, None
        
        # ==========================================
        # 阈值配置
        # ==========================================
        # Y坐标阈值（上下层分界）
        Y_THRESHOLD = 653
        # X坐标差阈值：区分单/双集装箱（约等于20尺箱长一半）
        X_SPLIT_THRESHOLD = 700

        down_key_hole = []
        up_key_hole = []

        # ── Step 1: 高度分层 ──
        # for lock in primary_truck.lock_button:
        for lock in lock_buttons:
            cy = lock.xywh[1]
            if cy > Y_THRESHOLD:
                down_key_hole.append(lock)
            else:
                up_key_hole.append(lock)

	        # ── Step 2: X轴降序排列（X越大越靠近车头）──
        down_key_hole.sort(key=lambda x: x.xywh[0], reverse=True)
        up_key_hole.sort(key=lambda x: x.xywh[0], reverse=True)

        front_locks = []
        rear_locks = []

        # ── Step 3: 核心数量与间距判定逻辑 ──
        for layer in [down_key_hole, up_key_hole]:
            L = len(layer)
            
            if L == 0:
                continue
                
	            # 场景A（L=1 或 L=2）：去除中线和车板判断后，默认归入前箱 (或根据你的具体业务补充简单判断)
            elif L <= 2:
                front_locks.extend(layer)
                
	            # 场景B（L=3）：ΔX 间距判定
            elif L == 3:
                cx0 = layer[0].xywh[0]
                cx1 = layer[1].xywh[0]
                delta_x = cx0 - cx1
                
                if delta_x > X_SPLIT_THRESHOLD:
	                    # 间距大：前箱2个锁孔，后箱1个锁孔
                    front_locks.extend(layer[:2])
                    rear_locks.append(layer[2])
                else:
	                    # 间距小：前箱1个锁孔，后箱2个锁孔
                    front_locks.append(layer[0])
                    rear_locks.extend(layer[1:])
                    
	            # 场景C（L≥4）：对半分
            else:
                front_locks.extend(layer[:2])
                rear_locks.extend(layer[2:4])

        # ── Step 4: 复用降级计算方法提取最终中心点 ──
        front_lock_center = self._cal_lock_center(front_locks)
        rear_lock_center = self._cal_lock_center(rear_locks)

        return front_lock_center, rear_lock_center

    def _calc_huge_cntr_lock_center(self, up_lock_buttons: list, down_lock_buttons: list, huge_cntr: list) -> list | None:
            
            # 安全校验：如果没有 huge_cntr，直接降级全部交由锁孔计算
            if not huge_cntr:
                other_lock_button_state = []
                other_lock_button_state.extend(up_lock_buttons)
                other_lock_button_state.extend(down_lock_buttons)
                return self._cal_lock_center(other_lock_button_state)
                
            guid_c = self.pick_center_params[self.cid]["guid_c"]
            
            # 提取大箱对象的坐标属性
            cntr_obj = huge_cntr[0]
            # p1p2 格式为 (x1, y1, x2, y2)。其中 x1 为左侧(车尾边缘)，x2 为右侧(车头边缘)
            cntr_x1 = cntr_obj.p1p2[0] 
            cntr_x2 = cntr_obj.p1p2[2] 
            cntr_cx = cntr_obj.xywh[0]

            center_x = 0.0
            center_y = 0.0

            if len(up_lock_buttons) == 2 and len(down_lock_buttons) == 1:
                up0_x = up_lock_buttons[0].xywh[0]
                up1_x = up_lock_buttons[1].xywh[0]
                down0_x = down_lock_buttons[0].xywh[0]
                
                # 判断下方锁孔离上方哪个锁孔更近 (以此判定是前部双锁孔还是后部双锁孔)
                is_double_lock_front = abs(up0_x - down0_x) < abs(up1_x - down0_x)
                
                if is_double_lock_front:
                    # 靠近车头两个锁孔: 前锁孔(up0) + 后边缘(x1)
                    center_x = (up0_x + cntr_x1) / 2.0 
                    center_y = (up_lock_buttons[0].xywh[1] + down_lock_buttons[0].xywh[1]) / 2.0
                else:
                    # 靠近车尾两个锁孔: 后锁孔(up1) + 前边缘(x2)
                    center_x = (up1_x + cntr_x2) / 2.0
                    center_y = (up_lock_buttons[1].xywh[1] + down_lock_buttons[0].xywh[1]) / 2.0
                    
            elif len(up_lock_buttons) == 1 and len(down_lock_buttons) == 1:
                up0_x = up_lock_buttons[0].xywh[0]
                
                if cntr_cx < guid_c:
                    # 靠近车头的两个锁孔存在: 前锁孔(up0) + 后边缘(x1)
                    center_x = (up0_x + cntr_x1) / 2.0 
                    center_y = (up_lock_buttons[0].xywh[1] + down_lock_buttons[0].xywh[1]) / 2.0
                else:
                    # 靠近车尾的两个锁孔存在: 后锁孔(up0) + 前边缘(x2)
                    center_x = (up0_x + cntr_x2) / 2.0
                    center_y = (up_lock_buttons[0].xywh[1] + down_lock_buttons[0].xywh[1]) / 2.0
                    
            else:                            
                # 其他情况聚合为原来的格式（剩下1个锁孔和4个锁孔的场景）
                other_lock_button_state = []
                other_lock_button_state.extend(up_lock_buttons)
                other_lock_button_state.extend(down_lock_buttons)
                
                # _cal_lock_center 返回的是 [cx, cy] 或者 None，做一下安全处理
                cal_res = self._cal_lock_center(other_lock_button_state)
                if cal_res is None:
                    return None
                return cal_res
            
            #logger.info(f"huge_cntr lock center calculated: ({center_x}, {center_y}) based on huge_cntr and lock buttons")
            
            return [center_x, center_y]

    def _log_truck_debug_info(self, cam: str, primary_truck: TruckPartPosition, container, offset_key: tuple) -> None:
            """
            统一的 DEBUG 日志打印辅助函数
            """
            # 1. 打印 lock_button 信息
            if hasattr(primary_truck, 'lock_button') and primary_truck.lock_button is not None:
                logger.info(f"[Camera {cam}] len(primary_truck.lock_button): {len(primary_truck.lock_button)}")
                logger.info(f"[Camera {cam}] primary_truck.lock_button: {primary_truck.lock_button}")

            # 2. 打印带有偏移量和不带偏移量的集装箱中心信息
            if container and offset_key in self.offset_params:
                offset_x, offset_y = self.offset_params[offset_key]
                w_offset_box_center = (container.xywh[0] + offset_x, container.xywh[1] + offset_y)
                
                logger.info(f"[Camera {cam}] w_offset_box_center: {w_offset_box_center}")
                logger.info(f"[Camera {cam}] w/o_offset_box_center: {container.xywh[0]}, {container.xywh[1]}")
                logger.info(f"[Camera {cam}] offset_params: {offset_x}, {offset_y}")

    # 抓放中心计算函数：
    # 内集卡——抓箱——车头朝左——前
    def _itk_pick_left_front(self, cam: str, primary_truck: TruckPartPosition, size: str) -> list | None:
        if primary_truck.f_container:
            return [
                primary_truck.f_container.xywh[0] + self.offset_params[(cam, "pick", "ITK", "front", None, "left")][0],
                primary_truck.f_container.xywh[1] + self.offset_params[(cam, "pick", "ITK", "front", None, "left")][1],
            ]

    # 内集卡——抓箱——车头朝左——后
    def _itk_pick_left_rear(self, cam: str, primary_truck: TruckPartPosition, size: str) -> list | None:
        if primary_truck.r_container:
            return [
                primary_truck.r_container.xywh[0] + self.offset_params[(cam, "pick", "ITK", "rear", None, "left")][0],
                primary_truck.r_container.xywh[1] + self.offset_params[(cam, "pick", "ITK", "rear", None, "left")][1],
            ]

    # 内集卡——抓箱——车头朝左——中
    def _itk_pick_left_center(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        # 集装箱在中间的情况都是f_container
        if primary_truck.f_container:
            return [
                primary_truck.f_container.xywh[0] + self.offset_params[(cam, "pick", "ITK", "center", size, "left")][0],
                primary_truck.f_container.xywh[1] + self.offset_params[(cam, "pick", "ITK", "center", size, "left")][1],
            ]

    # 内集卡——抓箱——车头朝右——中
    def _itk_pick_right_center(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        # 集装箱在中间的情况都是f_container
        if primary_truck.f_container:
            # offset_key
            offset_key = (cam, "pick", "ITK", "center", str(size), "right")
            # 日志
            self._log_truck_debug_info(cam, primary_truck, primary_truck.f_container, offset_key)

            # 置信度过滤锁孔
            valid_locks_input = filter_model_res_conf(primary_truck.lock_button)
       
            # 45尺则取40尺对应的锁孔，40尺则直接输出。输出cntr_size，留作虚拟引导补偿
            up_filered_lock_button, down_filered_lock_button, cntr_size = get_filtered_lock_btn_and_cntr_size(valid_locks_input)
            lock_center = self._calc_huge_cntr_lock_center(up_filered_lock_button, down_filered_lock_button, primary_truck.huge_cntr)
            # 锁孔计算集装箱中心
            # ===========start 临时y轴使用原方法（需要同步修改65x.config的PICK_CENTER_PARAMS）============
            if lock_center and cam=="38":
                logger.info(f"[Camera {cam}] lock_center: {lock_center}")
                # x无需 offset 偏移量,y轴使用原方法偏移量
                return [
                    lock_center[0],
                    primary_truck.f_container.xywh[1]
                    + self.offset_params[(cam, "pick", "ITK", "center", size, "right")][1],
                ]
            # ==============end 临时y轴使用原方法====================================================
            # if lock_center and cam=="38":
            #     logger.info(f"[Camera {cam}] lock_center: {lock_center}")
            #     # 无需 offset 偏移量
            #     return [
            #         lock_center[0],
            #         lock_center[1],
            #     ]

            return [
                primary_truck.f_container.xywh[0]
                + self.offset_params[(cam, "pick", "ITK", "center", size, "right")][0],
                primary_truck.f_container.xywh[1]
                + self.offset_params[(cam, "pick", "ITK", "center", size, "right")][1],
            ]

    # 内集卡——抓箱——车头朝右——前
    def _itk_pick_right_front(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if primary_truck.f_container:

            offset_key = (cam, "pick", "ITK", "front", None, "right")
            self._log_truck_debug_info(cam, primary_truck, primary_truck.f_container, offset_key)

            # 置信度过滤锁孔
            valid_locks_input = filter_model_res_conf(primary_truck.lock_button)

            # 双20尺
            if cam=="38" and len(primary_truck._20_cntr) > 1:
                front_lock_center, rear_lock_center = self._group_and_cal_lock_centers(valid_locks_input)
                logger.info(f"[Camera {cam}] front_lock_center: {front_lock_center}, rear_lock_center: {rear_lock_center}")
                
                # ===========start 临时y轴使用原方法（需要同步修改65x.config的PICK_CENTER_PARAMS）============
                if front_lock_center:
                    # x无需 offset 偏移量,y轴使用原方法偏移量
                    return [
                        front_lock_center[0],
                        primary_truck.f_container.xywh[1] + self.offset_params[(cam, "pick", "ITK", "front", None, "right")][1],
                    ]
                # ==============end 临时y轴使用原方法====================================================
                # if front_lock_center:
                #     return [
                #         front_lock_center[0],
                #         front_lock_center[1],
                #     ]
                else:
                    return None

            # 锁孔计算集装箱中心
            lock_center = self._cal_lock_center(valid_locks_input)
            # ===========start 临时y轴使用原方法（需要同步修改65x.config的PICK_CENTER_PARAMS）============
            if lock_center and cam=="38":
                logger.info(f"[Camera {cam}] lock_center: {lock_center}")
                # x无需 offset 偏移量,y轴使用原方法偏移量
                return [
                    lock_center[0],
                    primary_truck.f_container.xywh[1] + self.offset_params[(cam, "pick", "ITK", "front", None, "right")][1],
                ]
            # ==============end 临时y轴使用原方法====================================================
            # if lock_center and cam=="38":
            #     logger.info(f"[Camera {cam}] lock_center: {lock_center}")
            #     # 无需 offset 偏移量
            #     return [
            #         lock_center[0],
            #         lock_center[1],
            #     ]
            
            return [
                primary_truck.f_container.xywh[0] + self.offset_params[(cam, "pick", "ITK", "front", None, "right")][0],
                primary_truck.f_container.xywh[1] + self.offset_params[(cam, "pick", "ITK", "front", None, "right")][1],
            ]

    # 内集卡——抓箱——车头朝右——后
    def _itk_pick_right_rear(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if primary_truck.r_container:
            offset_key = (cam, "pick", "ITK", "rear", None, "right")
            self._log_truck_debug_info(cam, primary_truck, primary_truck.r_container, offset_key)

            # 置信度过滤锁孔
            valid_locks_input = filter_model_res_conf(primary_truck.lock_button)

            # 双20尺
            if cam=="38" and len(primary_truck._20_cntr) > 1:
                front_lock_center, rear_lock_center = self._group_and_cal_lock_centers(valid_locks_input)
                logger.info(f"[Camera {cam}] front_lock_center: {front_lock_center}, rear_lock_center: {rear_lock_center}")
                # if rear_lock_center:
                #     return [
                #         rear_lock_center[0],
                #         rear_lock_center[1],
                #     ]
                # ===========start 临时y轴使用原方法（需要同步修改65x.config的PICK_CENTER_PARAMS）============
                if rear_lock_center:
                    # x无需 offset 偏移量,y轴使用原方法偏移量
                    return [
                        rear_lock_center[0],
                        primary_truck.r_container.xywh[1] + self.offset_params[(cam, "pick", "ITK", "rear", None, "right")][1],
                    ]
                # ==============end 临时y轴使用原方法====================================================


            # 锁孔计算集装箱中心
            lock_center = self._cal_lock_center(valid_locks_input)
            # ===========start 临时y轴使用原方法（需要同步修改65x.config的PICK_CENTER_PARAMS）============
            if lock_center and cam == '38':
                # x无需 offset 偏移量,y轴使用原方法偏移量
                return [
                    lock_center[0],
                    primary_truck.r_container.xywh[1] + self.offset_params[(cam, "pick", "ITK", "rear", None, "right")][1],
                ]
            # ==============end 临时y轴使用原方法====================================================
            # if lock_center and cam=="38":
            #     logger.info(f"[Camera {cam}] lock_center: {lock_center}")
            #     # 无需 offset 偏移量
            #     return [
            #         lock_center[0],
            #         lock_center[1],
            #     ]

            return [
                primary_truck.r_container.xywh[0] + self.offset_params[(cam, "pick", "ITK", "rear", None, "right")][0],
                primary_truck.r_container.xywh[1] + self.offset_params[(cam, "pick", "ITK", "rear", None, "right")][1],
            ]

    # 内集卡——放箱——车头朝左——前
    def _itk_drop_left_front(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if len(primary_truck.forerunner) > 0 and len(primary_truck.locks) > 0 and len(primary_truck.car_board) > 0:
            front_locks_x = primary_truck.forerunner[0].xywh[0] + (primary_truck.forerunner[0].xywh[2] / 2)
            center_locks_x = primary_truck.locks[0].xywh[0] - (primary_truck.locks[0].xywh[2] / 2)
            guid_cx = (front_locks_x + center_locks_x) / 2
            guid_cy = primary_truck.car_board[0].xywh[1]
            return [
                guid_cx + self.offset_params[(cam, "drop", "ITK", "front", None, "left")][0],
                guid_cy + self.offset_params[(cam, "drop", "ITK", "front", None, "left")][1],
            ]

    # 内集卡——放箱——车头朝左——后
    def _itk_drop_left_rear(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if len(primary_truck.locks) > 0 and len(primary_truck.rear_locks) > 0 and len(primary_truck.car_board) > 0:
            center_locks_x = primary_truck.locks[0].xywh[0] + (primary_truck.locks[0].xywh[2] / 2)
            rear_locks_x = primary_truck.rear_locks[0].xywh[0] + (primary_truck.rear_locks[0].xywh[2] / 2)
            guid_cx = (center_locks_x + rear_locks_x) / 2
            guid_cy = primary_truck.car_board[0].xywh[1]
            return [
                guid_cx + self.offset_params[(cam, "drop", "ITK", "rear", None, "left")][0],
                guid_cy + self.offset_params[(cam, "drop", "ITK", "rear", None, "left")][1],
            ]

    # 内集卡——放箱——车头朝左——中
    def _itk_drop_left_center(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if size == "40":
            if len(primary_truck.front_locks) > 0 and len(primary_truck.car_board) > 0:
                front_locks_x = primary_truck.front_locks[0].xywh[0] + (primary_truck.front_locks[0].xywh[2] / 2)
                rear_locks_x = primary_truck.car_board[0].xywh[0] + (primary_truck.car_board[0].xywh[2] / 2)
                guid_cx = (front_locks_x + rear_locks_x) / 2
                guid_cy = primary_truck.car_board[0].xywh[1]
                return [
                    guid_cx + self.offset_params[(cam, "drop", "ITK", "center", size, "left")][0],
                    guid_cy + self.offset_params[(cam, "drop", "ITK", "center", size, "left")][1],
                ]
        elif size == "45":
            if (
                len(primary_truck.forerunner) > 0
                and len(primary_truck.rear_locks) > 0
                and len(primary_truck.car_board) > 0
            ):
                front_locks_x = primary_truck.forerunner[0].xywh[0] + (primary_truck.forerunner[0].xywh[2] / 2)
                rear_locks_x = primary_truck.rear_locks[0].xywh[0] + (primary_truck.rear_locks[0].xywh[2] / 2)
                guid_cx = (front_locks_x + rear_locks_x) / 2
                guid_cy = primary_truck.car_board[0].xywh[1]
                return [
                    guid_cx + self.offset_params[(cam, "drop", "ITK", "center", size, "left")][0],
                    guid_cy + self.offset_params[(cam, "drop", "ITK", "center", size, "left")][1],
                ]

    # 内集卡——放箱——车头朝右——中
    def _itk_drop_right_center(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if size == "40":
            if len(primary_truck.front_locks) > 0 and len(primary_truck.car_board) > 0:
                front_locks_x = primary_truck.front_locks[0].xywh[0] - (primary_truck.front_locks[0].xywh[2] / 2)
                rear_locks_x = primary_truck.car_board[0].xywh[0] - (primary_truck.car_board[0].xywh[2] / 2)
                guid_cx = (front_locks_x + rear_locks_x) / 2
                guid_cy = primary_truck.car_board[0].xywh[1]
                return [
                    guid_cx + self.offset_params[(cam, "drop", "ITK", "center", size, "right")][0],
                    guid_cy + self.offset_params[(cam, "drop", "ITK", "center", size, "right")][1],
                ]
            else:
                if len(primary_truck.car_board) > 0:
                    front_locks_x = primary_truck.car_board[0].xywh[0] + (primary_truck.car_board[0].xywh[2] / 2)
                    rear_locks_x = primary_truck.car_board[0].xywh[0] - (primary_truck.car_board[0].xywh[2] / 2)
                    guid_cx = (front_locks_x + rear_locks_x) / 2
                    guid_cy = primary_truck.car_board[0].xywh[1]
                    return [
                        guid_cx + self.offset_params[(cam, "drop", "ITK", "center", size, "right")][0],
                        guid_cy + self.offset_params[(cam, "drop", "ITK", "center", size, "right")][1],
                    ]
        elif size == "45":
            if (
                len(primary_truck.forerunner) > 0
                and len(primary_truck.rear_locks) > 0
                and len(primary_truck.car_board) > 0
            ):
                front_locks_x = primary_truck.forerunner[0].xywh[0] - (primary_truck.forerunner[0].xywh[2] / 2)
                rear_locks_x = primary_truck.rear_locks[0].xywh[0] - (primary_truck.rear_locks[0].xywh[2] / 2)
                guid_cx = (front_locks_x + rear_locks_x) / 2
                guid_cy = primary_truck.car_board[0].xywh[1]
                return [
                    guid_cx + self.offset_params[(cam, "drop", "ITK", "center", size, "right")][0],
                    guid_cy + self.offset_params[(cam, "drop", "ITK", "center", size, "right")][1],
                ]
            else:
                if len(primary_truck.car_board) > 0:
                    front_locks_x = primary_truck.car_board[0].xywh[0] + (primary_truck.car_board[0].xywh[2] / 2)
                    rear_locks_x = primary_truck.car_board[0].xywh[0] - (primary_truck.car_board[0].xywh[2] / 2)
                    guid_cx = (front_locks_x + rear_locks_x) / 2
                    guid_cy = primary_truck.car_board[0].xywh[1]
                    return [
                        guid_cx + self.offset_params[(cam, "drop", "ITK", "center", size, "right")][0],
                        guid_cy + self.offset_params[(cam, "drop", "ITK", "center", size, "right")][1],
                    ]

    # # 内集卡——放箱——车头朝右——前
    # def _itk_drop_right_front(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
    #     if len(primary_truck['forerunner']) > 0 and len(primary_truck['locks']) > 0 and len(primary_truck['car_board']) > 0:
    #         front_locks_x = primary_truck['forerunner'][0].xywh[0] - (primary_truck['forerunner'][0].xywh[2] / 2)
    #         center_locks_x = primary_truck['locks'][0].xywh[0] + (primary_truck['locks'][0].xywh[2] / 2)
    #         guid_cx = (front_locks_x + center_locks_x) / 2
    #         guid_cy = primary_truck['car_board'][0].xywh[1]
    #         return [guid_cx + self.offset_params[(cam, 'drop', 'ITK', 'front', None, 'right')][0],
    #                              guid_cy + self.offset_params[(cam, 'drop', 'ITK', 'front', None, 'right')][1]]

    # 内集卡——放箱——车头朝右——前
    def _itk_drop_right_front(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if (
            len(primary_truck.forerunner) > 0
            and len(primary_truck.locks) > 0
            and len(primary_truck.car_board) > 0
            and len(primary_truck.front_locks) > 0
        ):
            front_locks_x = primary_truck.front_locks[0].xywh[0] - (primary_truck.front_locks[0].xywh[2] / 2)
            center_locks_x = primary_truck.locks[0].xywh[0] + (primary_truck.locks[0].xywh[2] / 2)
            forerunner_x = primary_truck.forerunner[0].xywh[0] - (primary_truck.forerunner[0].xywh[2] / 2)
            # print(front_locks_x, center_locks_x, forerunner_x)
            if cam in ["19", "20"]:
                if (front_locks_x - center_locks_x) / 2 < 200:
                    guid_cx = (forerunner_x + center_locks_x) / 2
                else:
                    guid_cx = (front_locks_x + center_locks_x) / 2
            elif cam in ["38"]:
                if (front_locks_x - center_locks_x) / 2 < 500:
                    guid_cx = (forerunner_x + center_locks_x) / 2
                else:
                    guid_cx = (front_locks_x + center_locks_x) / 2

            guid_cy = primary_truck.car_board[0].xywh[1]

            if abs(guid_cx - self.center_params[cam]["guid_c"]) < 5:
                return [
                    guid_cx,
                    guid_cy + self.offset_params[(cam, "drop", "ITK", "front", None, "right")][1],
                ]
            else:
                return [
                    guid_cx + self.offset_params[(cam, "drop", "ITK", "front", None, "right")][0],
                    guid_cy + self.offset_params[(cam, "drop", "ITK", "front", None, "right")][1],
                ]

        elif len(primary_truck.car_board) > 0:  # TODO 前后导板未识别到，用车板中心
            board_cx = primary_truck.car_board[0].xywh[0]
            board_cy = primary_truck.car_board[0].xywh[1]
            return [board_cx, board_cy]

    # 内集卡——放箱——车头朝右——后
    def _itk_drop_right_rear(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if len(primary_truck.locks) > 0 and len(primary_truck.car_board) > 0 and len(primary_truck.rear_locks) > 0:
            center_locks_x = primary_truck.locks[0].xywh[0] - (primary_truck.locks[0].xywh[2] / 2)
            rear_locks_x = primary_truck.rear_locks[0].xywh[0] - (primary_truck.rear_locks[0].xywh[2] / 2)
            guid_cx = (center_locks_x + rear_locks_x) / 2
            guid_cy = primary_truck.car_board[0].xywh[1]
            return [
                guid_cx + self.offset_params[(cam, "drop", "ITK", "rear", None, "right")][0],
                guid_cy + self.offset_params[(cam, "drop", "ITK", "rear", None, "right")][1],
            ]
        elif len(primary_truck.car_board) > 0:  # TODO 前后导板未识别到，用车板中心
            board_cx = primary_truck.car_board[0].xywh[0]
            board_cy = primary_truck.car_board[0].xywh[1]
            return [board_cx, board_cy]
        elif cam == "38" and len(primary_truck.locks) > 0 and len(primary_truck.car_board) == 0 and len(primary_truck.rear_locks) > 0:  # 车板未识别到，用后锁孔中心补偿guid_cy
            center_locks_x = primary_truck.locks[0].xywh[0] - (primary_truck.locks[0].xywh[2] / 2)
            rear_locks_x = primary_truck.rear_locks[0].xywh[0] - (primary_truck.rear_locks[0].xywh[2] / 2)
            guid_cx = (center_locks_x + rear_locks_x) / 2

            # 获取后锁的数量
            num_locks = len(primary_truck.rear_locks)
            # 根据后锁数量计算 guid_cy
            if num_locks == 1:
                # 只有 1 个后锁时，直接取该锁的中心点 y 坐标
                guid_cy = primary_truck.rear_locks[0].xywh[1]
                logger.info(f"信息：车板未识别到，后锁数量为 1，guid_cy 使用该锁的 y 坐标: {guid_cy}")
            elif num_locks == 2:
                # 有 2 个后锁时，取两个锁中心点 y 坐标的平均值
                guid_cy = (primary_truck.rear_locks[0].xywh[1] + primary_truck.rear_locks[1].xywh[1]) / 2
            else:
                logger.warning(f"警告：后锁数量异常，无法计算guid_cy,当前数量为 {num_locks}")
                guid_cy = 0

            return [
                guid_cx + self.offset_params[(cam, "drop", "ITK", "rear", None, "right")][0],
                guid_cy + self.offset_params[(cam, "drop", "ITK", "rear", None, "right")][1],
            ]

    # 外集卡——抓箱——车头朝左——前
    def _otk_pick_left_front(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if primary_truck.f_container:
            return [
                primary_truck.f_container.xywh[0] + self.offset_params[(cam, "pick", "OTK", "front", None, "left")][0],
                primary_truck.f_container.xywh[1] + self.offset_params[(cam, "pick", "OTK", "front", None, "left")][1],
            ]

    # 外集卡——抓箱——车头朝左——后
    def _otk_pick_left_rear(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if primary_truck.r_container:
            return [
                primary_truck.r_container.xywh[0] + self.offset_params[(cam, "pick", "OTK", "rear", None, "left")][0],
                primary_truck.r_container.xywh[1] + self.offset_params[(cam, "pick", "OTK", "rear", None, "left")][1],
            ]

    # 外集卡——抓箱——车头朝左——中
    def _otk_pick_left_center(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if primary_truck.f_container:
            return [
                primary_truck.f_container.xywh[0] + self.offset_params[(cam, "pick", "OTK", "center", size, "left")][0],
                primary_truck.f_container.xywh[1] + self.offset_params[(cam, "pick", "OTK", "center", size, "left")][1],
            ]

    # 外集卡——抓箱——车头朝右——中
    def _otk_pick_right_center(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if primary_truck.f_container:
            # offset_key
            offset_key = (cam, "pick", "OTK", "center", str(size), "right")
            # 日志
            self._log_truck_debug_info(cam, primary_truck, primary_truck.f_container, offset_key)

            # 置信度过滤锁孔
            valid_locks_input = filter_model_res_conf(primary_truck.lock_button)
       
            # 45尺则取40尺对应的锁孔，40尺则直接输出。输出cntr_size，留作虚拟引导补偿
            up_filered_lock_button, down_filered_lock_button, cntr_size = get_filtered_lock_btn_and_cntr_size(valid_locks_input)
            lock_center = self._calc_huge_cntr_lock_center(up_filered_lock_button, down_filered_lock_button, primary_truck.huge_cntr)
            # 锁孔计算集装箱中心
            if lock_center and cam=="38":
                logger.info(f"[Camera {cam}] lock_center: {lock_center}")
                # x无需 offset 偏移量,y轴使用原方法偏移量
                return [
                    lock_center[0],
                    primary_truck.f_container.xywh[1]
                    + self.offset_params[(cam, "pick", "OTK", "center", size, "right")][1],
                ]
            # if lock_center and cam=="38":
            #     logger.info(f"[Camera {cam}] lock_center: {lock_center}")
            #     # 无需 offset 偏移量
            #     return [
            #         lock_center[0],
            #         lock_center[1],
            #     ]

            return [
                primary_truck.f_container.xywh[0]
                + self.offset_params[(cam, "pick", "OTK", "center", size, "right")][0],
                primary_truck.f_container.xywh[1]
                + self.offset_params[(cam, "pick", "OTK", "center", size, "right")][1],
            ]

    # 外集卡——抓箱——车头朝右——前
    def _otk_pick_right_front(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if primary_truck.f_container:
            offset_key = (cam, "pick", "OTK", "front", None, "right")
            self._log_truck_debug_info(cam, primary_truck, primary_truck.f_container, offset_key)

            # 置信度过滤锁孔
            valid_locks_input = filter_model_res_conf(primary_truck.lock_button)

            # 双20尺
            if cam=="38" and len(primary_truck._20_cntr) > 1:
                front_lock_center, rear_lock_center = self._group_and_cal_lock_centers(valid_locks_input)
                logger.info(f"[Camera {cam}] front_lock_center: {front_lock_center}, rear_lock_center: {rear_lock_center}")
                
                # ===========start 临时y轴使用原方法（需要同步修改65x.config的PICK_CENTER_PARAMS）============
                if front_lock_center:
                    # x无需 offset 偏移量,y轴使用原方法偏移量
                    return [
                        front_lock_center[0],
                        primary_truck.f_container.xywh[1] + self.offset_params[(cam, "pick", "OTK", "front", None, "right")][1],
                    ]
                # ==============end 临时y轴使用原方法====================================================
                # if front_lock_center:
                #     return [
                #         front_lock_center[0],
                #         front_lock_center[1],
                #     ]
                else:
                    return None

            # 锁孔计算集装箱中心
            lock_center = self._cal_lock_center(valid_locks_input)
            # ===========start 临时y轴使用原方法（需要同步修改65x.config的PICK_CENTER_PARAMS）============
            if lock_center and cam=="38":
                logger.info(f"[Camera {cam}] lock_center: {lock_center}")
                # x无需 offset 偏移量,y轴使用原方法偏移量
                return [
                    lock_center[0],
                    primary_truck.f_container.xywh[1] + self.offset_params[(cam, "pick", "OTK", "front", None, "right")][1],
                ]
            # ==============end 临时y轴使用原方法====================================================
            # if lock_center and cam=="38":
            #     logger.info(f"[Camera {cam}] lock_center: {lock_center}")
            #     # 无需 offset 偏移量
            #     return [
            #         lock_center[0],
            #         lock_center[1],
            #     ]

            return [
                primary_truck.f_container.xywh[0] + self.offset_params[(cam, "pick", "OTK", "front", None, "right")][0],
                primary_truck.f_container.xywh[1] + self.offset_params[(cam, "pick", "OTK", "front", None, "right")][1],
            ]

    # 外集卡——抓箱——车头朝右——后
    def _otk_pick_right_rear(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if primary_truck.r_container:

            offset_key = (cam, "pick", "OTK", "rear", None, "right")
            self._log_truck_debug_info(cam, primary_truck, primary_truck.r_container, offset_key)

            # 置信度过滤锁孔
            valid_locks_input = filter_model_res_conf(primary_truck.lock_button)

            # 双20尺
            if cam=="38" and len(primary_truck._20_cntr) > 1:
                front_lock_center, rear_lock_center = self._group_and_cal_lock_centers(valid_locks_input)
                logger.info(f"[Camera {cam}] front_lock_center: {front_lock_center}, rear_lock_center: {rear_lock_center}")
                # if rear_lock_center:
                #     return [
                #         rear_lock_center[0],
                #         rear_lock_center[1],
                #     ]
                # ===========start 临时y轴使用原方法（需要同步修改65x.config的PICK_CENTER_PARAMS）============
                if rear_lock_center:
                    # x无需 offset 偏移量,y轴使用原方法偏移量
                    return [
                        rear_lock_center[0],
                        primary_truck.r_container.xywh[1] + self.offset_params[(cam, "pick", "OTK", "rear", None, "right")][1],
                    ]
                # ==============end 临时y轴使用原方法====================================================


            # 锁孔计算集装箱中心
            lock_center = self._cal_lock_center(valid_locks_input)
            # ===========start 临时y轴使用原方法（需要同步修改65x.config的PICK_CENTER_PARAMS）============
            if lock_center and cam=="38":
                # x无需 offset 偏移量,y轴使用原方法偏移量
                return [
                    lock_center[0],
                    primary_truck.r_container.xywh[1] + self.offset_params[(cam, "pick", "OTK", "rear", None, "right")][1],
                ]
            # ==============end 临时y轴使用原方法====================================================
            # if lock_center and cam=="38":
            #     logger.info(f"[Camera {cam}] lock_center: {lock_center}")
            #     # 无需 offset 偏移量
            #     return [
            #         lock_center[0],
            #         lock_center[1],
            #     ]

            return [
                primary_truck.r_container.xywh[0] + self.offset_params[(cam, "pick", "OTK", "rear", None, "right")][0],
                primary_truck.r_container.xywh[1] + self.offset_params[(cam, "pick", "OTK", "rear", None, "right")][1],
            ]

    # 外集卡——放箱——车头朝左——前
    def _otk_drop_left_front(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if len(primary_truck.outside_car_board) > 0:
            bx = 1500 if cam == "38" else 800
            if primary_truck.outside_car_board[0].xywh[2] > bx:  # 空车板， TODO 带箱状态的逻辑
                guid_x = primary_truck.outside_car_board[0].xywh[0] - (primary_truck.outside_car_board[0].xywh[2] / 4)
            else:
                guid_x = primary_truck.outside_car_board[0].xywh[0]
            guid_y = primary_truck.outside_car_board[0].xywh[1]
            return [
                guid_x + self.offset_params[(cam, "drop", "OTK", "front", None, "left")][0],
                guid_y + self.offset_params[(cam, "drop", "OTK", "front", None, "left")][1],
            ]

    # 外集卡——放箱——车头朝左——后
    def _otk_drop_left_rear(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if len(primary_truck.outside_car_board) > 0:
            bx = 1500 if cam == "38" else 800
            if primary_truck.outside_car_board[0].xywh[2] > bx:  # 空车板， TODO 带箱状态的逻辑
                guid_x = primary_truck.outside_car_board[0].xywh[0] + (primary_truck.outside_car_board[0].xywh[2] / 4)
            else:
                guid_x = primary_truck.outside_car_board[0].xywh[0]
            guid_y = primary_truck.outside_car_board[0].xywh[1]
            return [
                guid_x + self.offset_params[(cam, "drop", "OTK", "rear", None, "left")][0],
                guid_y + self.offset_params[(cam, "drop", "OTK", "rear", None, "left")][1],
            ]

    # 外集卡——放箱——车头朝左——中
    def _otk_drop_left_center(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if len(primary_truck.outside_car_board) > 0:
            return [
                primary_truck.outside_car_board[0].xywh[0]
                + self.offset_params[(cam, "drop", "OTK", "center", size, "left")][0],
                primary_truck.outside_car_board[0].xywh[1]
                + self.offset_params[(cam, "drop", "OTK", "center", size, "left")][1],
            ]

    # 外集卡——放箱——车头朝右——中
    def _otk_drop_right_center(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if len(primary_truck.outside_car_board) > 0:
            return [
                primary_truck.outside_car_board[0].xywh[0]
                + self.offset_params[(cam, "drop", "OTK", "center", size, "right")][0],
                primary_truck.outside_car_board[0].xywh[1]
                + self.offset_params[(cam, "drop", "OTK", "center", size, "right")][1],
            ]

    # 外集卡——放箱——车头朝右——前
    def _otk_drop_right_front(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if len(primary_truck.outside_car_board) > 0:
            bx = 1500 if cam == "38" else 800
            if primary_truck.outside_car_board[0].xywh[2] > bx:  # 空车板， TODO 带箱状态的逻辑
                guid_x = primary_truck.outside_car_board[0].xywh[0] + (primary_truck.outside_car_board[0].xywh[2] / 4)
            else:
                guid_x = primary_truck.outside_car_board[0].xywh[0]
            guid_y = primary_truck.outside_car_board[0].xywh[1]
            return [
                guid_x + self.offset_params[(cam, "drop", "OTK", "front", None, "right")][0],
                guid_y + self.offset_params[(cam, "drop", "OTK", "front", None, "right")][1],
            ]

    # 外集卡——放箱——车头朝右——后
    def _otk_drop_right_rear(self, cam: str, primary_truck: TruckPartPosition, size: int) -> list | None:
        if len(primary_truck.outside_car_board) > 0:
            bx = 1500 if cam == "38" else 800
            if primary_truck.outside_car_board[0].xywh[2] > bx:  # 空车板， TODO 带箱状态的逻辑
                guid_x = primary_truck.outside_car_board[0].xywh[0] - (primary_truck.outside_car_board[0].xywh[2] / 4)
            else:
                guid_x = primary_truck.outside_car_board[0].xywh[0]
            guid_y = primary_truck.outside_car_board[0].xywh[1]
            return [
                guid_x + self.offset_params[(cam, "drop", "OTK", "rear", None, "right")][0],
                guid_y + self.offset_params[(cam, "drop", "OTK", "rear", None, "right")][1],
            ]

def match_guid_task_with_load_state(truck_load_state: str, guid_task: GuidTask) -> bool:
    pos = guid_task.truck_pos
    size = guid_task.cntr_size
    action = "pick" if guid_task.pick_or_drop == 1 else "drop"

    if pos == "center":
        if action == "drop":
            # 中间放箱时必须空车
            return truck_load_state == TruckLoadState.EMPTY
        elif action == "pick":
            if truck_load_state not in [TruckLoadState.MIDDLE_20, TruckLoadState.LARGE_40, TruckLoadState.LARGE_45]:
                return False
            if size == 20:
                return truck_load_state == TruckLoadState.MIDDLE_20
            elif size == 40:
                return truck_load_state == TruckLoadState.LARGE_40
            elif size == 45:
                return truck_load_state == TruckLoadState.LARGE_45
            else:
                return False

    elif pos == "front":
        if action == "drop":
            return truck_load_state in [TruckLoadState.EMPTY, TruckLoadState.REAR_20]
        elif action == "pick":
            return truck_load_state in [TruckLoadState.FRONT_20, TruckLoadState.DOUBLE_20]

    elif pos == "rear":
        if action == "drop":
            return truck_load_state in [TruckLoadState.EMPTY, TruckLoadState.FRONT_20]
        elif action == "pick":
            return truck_load_state in [TruckLoadState.REAR_20, TruckLoadState.DOUBLE_20]
    return False
