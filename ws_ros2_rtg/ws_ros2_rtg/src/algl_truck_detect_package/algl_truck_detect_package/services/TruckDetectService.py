import math
from typing import Optional
from algl_truck_detect_package.utils.common_util import get_filtered_lock_btn_and_cntr_size, filter_model_res_conf
import numpy as np
from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig
from algl_truck_detect_package.data_objects import (
    TruckDetectInput,
    TruckDetectResult,
    TruckCarNumInput,
    TruckAlglResult,
    TruckGuidPosResult,
    TruckPartPosition,
    TruckLoadState,
    TruckModelResult,
)
from sensor_device_interfaces.msg import PlcMsg
from rtg_algorithm_interfaces.msg import GuidTask
from rtg_common_package.base.process_base import AlglProcessIOHelper

from algorithms_package.algl_utils.ImageProcess import ImageProcess


class TruckDetectService:
    def __init__(
        self,
        cid: str,
        config: AlglTruckDetectConfig,
        car_num_process_io_helper: AlglProcessIOHelper[TruckCarNumInput],
        image_process: ImageProcess,
    ) -> None:
        self.cid: str = cid
        self.image_process: ImageProcess = image_process
        self.process_io_helper: AlglProcessIOHelper[TruckCarNumInput] = car_num_process_io_helper

        self.detect_area = config.DETECT_AREA
        self.has_truck_area = config.HAS_TRUCK_AREA
        self.car_num_area = config.CAR_NUM_AREA
        self.cntr_size = config.CNTR_SIZE
        self.center_params = config.CENTER_PARAMS
        self.car_polygon_margins = config.CAR_POLYGON_MARGINS
        self.detect_polygon = np.array(self.detect_area[cid]).reshape(-1, 2)
        self.truck_polygon = np.array(self.has_truck_area[cid]).reshape(-1, 2)
        self.plc_info: Optional[PlcMsg] = None
        self.guid_task: Optional[GuidTask] = None

    def update_input(self, input: TruckDetectInput) -> None:
        self.plc_info = input.plc_info
        self.guid_task = input.guid_task

    # region 解析识别结果
    def parsing_model_res(self, cid: str, obj_lst: list[tuple]) -> TruckGuidPosResult:
        def select_primary_idx(car_list: list[TruckPartPosition]) -> int | None:
            if not car_list:
                return None

            center_x = self.center_params[cid]["guid_c"]

            return min(
                range(len(car_list)),
                key=lambda i: abs(car_list[i].car.xywh[0] - center_x),
            )

        return TruckGuidPosResult.create(
            obj_lst, self.detect_polygon, self.image_process, select_primary_idx, self.car_polygon_margins
        )

    # endregion

    # region 设置是否有集卡Flag
    def set_has_truck(self, cid: str, guid_pos: TruckGuidPosResult, det_res: TruckDetectResult):
        if not guid_pos.car_list:
            det_res.has_truck = False
            det_res.region_has_truck = False
            # 有无集卡 notice: 是否需要增加信号保持
            if not det_res.has_truck:
                for field in TruckPartPosition.LIST_FIELDS:
                    if len(getattr(guid_pos.others, field)) > 0:
                        det_res.has_truck = True
                        return
            return

        det_res.has_truck = True
        for car_pos in guid_pos.car_list:
            x1, y1, _, _ = car_pos.car.xywh
            if self.image_process.is_point_in_mask((x1, y1), self.truck_polygon):
                det_res.region_has_truck = True
                break

    # endregion

    # region 计算车头朝向
    # TODO 是否有必要根据堆场给默认朝向数值 or 校验逻辑
    def set_truck_direction(self, primary_truck: TruckPartPosition, det_res: TruckDetectResult):
        result = "none"
        confident = 0.0
        car_front = primary_truck.car_front
        if len(car_front) > 0:
            truck_head_x = car_front[0].xywh[0]

            # 其他可能识别到的物体的x坐标
            parts = [
                "car_board",
                "rear_locks",
                "forerunner",
                "locks",
                "front_locks",
                "_20_cntr",
                "huge_cntr",
                "car",
                "outside_car_board",
                "outside_locks",
                "lock_button",
            ]
            for part in parts:
                obj = getattr(primary_truck, part, None)
                if obj is None:
                    continue

                if part == "car":
                    item = obj  # car 是对象
                else:
                    if not obj:  # 列表为空
                        continue
                    item = obj[0]

                confident = min(car_front[0].score, item.score)
                result = "right" if truck_head_x > item.xywh[0] else "left"
                break
        else:
            parts_priority = [
                ("forerunner", primary_truck.forerunner),
                ("front_locks", primary_truck.front_locks),
                ("rear_locks", primary_truck.rear_locks),
                ("_20_cntr", primary_truck._20_cntr),
                ("huge_cntr", primary_truck.huge_cntr),
                ("car_board", primary_truck.car_board),
            ]

            detected_parts = []
            for name, item in parts_priority:
                if len(item) > 0:
                    detected_parts.append((name, item[0].xywh[0]))

            # 至少要两个部件才可能判断方向
            if len(detected_parts) >= 2:
                legal_combos = [
                    ("forerunner", "front_locks"),
                    ("forerunner", "rear_locks"),
                    ("forerunner", "_20_cntr"),
                    ("forerunner", "huge_cntr"),
                    ("forerunner", "car_board"),
                    ("front_locks", "rear_locks"),
                    ("front_locks", "_20_cntr"),
                    ("front_locks", "huge_cntr"),
                    ("front_locks", "car_board"),
                    ("_20_cntr", "rear_locks"),
                    ("huge_cntr", "rear_locks"),
                    ("car_board", "rear_locks"),
                ]

                detected_dict = dict(detected_parts)

                for head_part, tail_part in legal_combos:
                    if head_part in detected_dict and tail_part in detected_dict:
                        confident = min(
                            getattr(primary_truck, head_part)[0].score, getattr(primary_truck, tail_part)[0].score
                        )
                        # 头部在右边 → 车向右
                        result = "right" if detected_dict[head_part] > detected_dict[tail_part] else "left"
                        break

        det_res.truck_direction = TruckAlglResult(
            state=1 if result != "none" else 2, confident=confident, result=result
        )

    # endregion

    # region 获取车顶号
    def detect_car_num(self, cid: str, img: np.ndarray, primary_truck: TruckPartPosition, head_dir: str):
        if self.plc_info is None or not primary_truck.car_front:
            return

        car_num_polygon = self._get_car_num_polygon(cid, head_dir)
        p1p2 = primary_truck.car_front[0].p1p2

        self.process_io_helper.put_input(
            id=cid,
            frame=img,
            payload=TruckCarNumInput("car_num", car_num_polygon, p1p2),
        )

    def _get_car_num_polygon(self, cid: str, head_dir: str) -> np.ndarray:
        car_num_polygon = np.array(self.has_truck_area[str(cid)]).reshape(-1, 2)
        if self.guid_task is not None and head_dir != "none" and cid != "38":
            car_num_polygon = np.array(self.car_num_area[str(cid)][self.guid_task.truck_pos][head_dir]).reshape(-1, 2)
        return car_num_polygon

    # endregion

    # region 设置基础属性
    def set_truck_base_params(self, primary_truck: TruckPartPosition, det_res: TruckDetectResult):
        det_res.truck_x = float(primary_truck.car.xywh[0])
        det_res.truck_y = float(primary_truck.car.xywh[1])
        det_res.truck_head_conf = primary_truck.car_front_score

    # endregion

    # region 统一判断算法结果是否有更新并处理更新
    def save_img_if_algl_res_update(
        self, cid: str, img: np.ndarray, det_res: TruckDetectResult, update_status: dict[str, bool]
    ):
        if any(update_status.values()):
            img_pth, time_stamp = self.image_process._save_normal_img(img, "truck_detect_node", cid)

            for field, changed in update_status.items():
                algl_res: TruckAlglResult = getattr(det_res, field)
                if changed:
                    algl_res.image.image_path = img_pth
                    algl_res.image.datetime = time_stamp

    # endregion

    # region 判断内外集卡
    def set_truck_type(self, cid: str, primary_truck: TruckPartPosition, det_res: TruckDetectResult):
        # TODO 同一辆车图片保存最新的一次结果
        ITK_ENTITYS = ["forerunner", "rear_locks", "locks", "front_locks"]
        OTK_ENTITYS = ["outside_car_board", "outside_locks"]
        truck_type = det_res.truck_type
        truck_type.state = 1
        truck_type.confident = 0.0

        for itk_item in ITK_ENTITYS:
            itk_part: list[TruckModelResult] = getattr(primary_truck, itk_item)
            if len(itk_part) > 0:
                truck_type.result = "ITK"
                truck_type.confident = max(p.score for p in itk_part)
                return

        for otk_item in OTK_ENTITYS:
            otk_part: list[TruckModelResult] = getattr(primary_truck, otk_item)
            if len(otk_part) > 0:
                truck_type.result = "OTK"
                truck_type.confident = max(p.score for p in otk_part)
                return

        # 如果上述没区分出内外集卡，且带了两个箱子/一个大箱，那么认为是外集卡，内集卡双箱可以看到别的特征
        # 带箱：内集卡多少也能识别出前后导板
        if len(primary_truck._20_cntr) > 0 or len(primary_truck.huge_cntr) > 0:
            # if cid != "38":
            truck_type.result = "OTK"
            truck_type.confident = 0.5
            return

    # endregion

    # region 获取集卡带箱状态
    def set_load_state(self, cid: str, primary_truck: TruckPartPosition, det_res: TruckDetectResult):
        direction = det_res.truck_direction.result
        count = 0
        result = "none"
        confident = 0.0
        # 如果识别到大箱：
        if primary_truck.huge_cntr:
            count = 1
            confident = primary_truck.huge_cntr[0].score
            if cid in ["19", "20"] and primary_truck.huge_cntr_width > self.cntr_size[cid]["40"]:
                result = TruckLoadState.LARGE_45
            if cid == "38":
                filtered_lock_button = filter_model_res_conf(primary_truck.lock_button, 0.5)
                _, _, cntr_size = get_filtered_lock_btn_and_cntr_size(filtered_lock_button)
                if cntr_size == 45:
                    result = TruckLoadState.LARGE_45  # 识别到huge_cntr且大于40尺箱标准尺寸为45尺箱 TODO 待验证
                    confident = 1.4
                else:
                    result = TruckLoadState.LARGE_40  # 识别到huge_cntr且不满足45尺箱标准尺寸,为40c尺箱
            else:
                # if primary_truck.huge_cntr_width > self.cntr_size[cid]["20"] + 300:
                result = TruckLoadState.LARGE_40  # 识别到huge_cntr且大于20尺箱标准尺寸,为40c尺箱

        # 如果识别到两个小箱：
        elif len(primary_truck._20_cntr) == 2:
            count = 2
            result = TruckLoadState.DOUBLE_20
            confident = (primary_truck._20_cntr[0].score + primary_truck._20_cntr[1].score) / 2
        # 如果识别到一个小箱：
        elif len(primary_truck._20_cntr) == 1:
            count = 1
            car_board_lst = primary_truck.car_board + primary_truck.outside_car_board
            if (
                len(car_board_lst) == 2
                and ((primary_truck._20_cntr_1st_x - car_board_lst[0].xywh[0]) * (primary_truck._20_cntr_1st_x - car_board_lst[1].xywh[0])) < 0
            ):
                result = TruckLoadState.MIDDLE_20
                confident = min(
                    [
                        primary_truck._20_cntr[0].score,
                        car_board_lst[0].score,
                        car_board_lst[1].score,
                    ]
                )
            elif len(car_board_lst) == 1 and direction != "none":
                is_20_right_of_carboard = (primary_truck._20_cntr_1st_x - primary_truck.car_board_x) > 0
                is_20_in_front = is_20_right_of_carboard if direction == "right" else not is_20_right_of_carboard
                result = TruckLoadState.FRONT_20 if is_20_in_front else TruckLoadState.REAR_20
                confident = min(
                    [primary_truck._20_cntr[0].score, primary_truck.car_board_score, det_res.truck_direction.confident]
                )
            else:
                count = 1
                result = TruckLoadState.FRONT_20
                confident = primary_truck._20_cntr[0].score

        # 如果只识别到车板：
        elif primary_truck.car_board or primary_truck.outside_car_board:
            result = TruckLoadState.EMPTY
            confident = primary_truck.car_board_score

        det_res.container_count = count
        if count == 2:
            det_res.container_pos["cntr1"].container_size = 20
            det_res.container_pos["cntr2"].container_size = 20
        elif count == 1:
            if result == TruckLoadState.LARGE_40:
                det_res.container_pos["cntr1"].container_size = 40
            elif result == TruckLoadState.LARGE_45:
                det_res.container_pos["cntr1"].container_size = 45
            elif result in [TruckLoadState.FRONT_20, TruckLoadState.MIDDLE_20]:
                det_res.container_pos["cntr1"].container_size = 20
            elif result == TruckLoadState.REAR_20:
                det_res.container_pos["cntr2"].container_size = 20

        # weight = 1.0
        # if result == TruckLoadState.DOUBLE_20:
        #     weight = 1.0
        # elif result == TruckLoadState.LARGE_45:
        #     weight = 0.9
        # elif result in [TruckLoadState.LARGE_40, TruckLoadState.MIDDLE_20]:
        #     weight = 0.85
        # elif result in [TruckLoadState.REAR_20, TruckLoadState.FRONT_20]:
        #     weight = 0.85

        # confident = confident * weight
        det_res.truck_load_state = TruckAlglResult(state=1, confident=confident, result=result)

    # endregion

    # region 设置前后箱信息
    def _judge_f_r_container(self, det_res: TruckDetectResult, primary_truck: TruckPartPosition):
        head_dir = det_res.truck_direction.result
        # 双箱：
        if len(primary_truck._20_cntr) > 1:
            if head_dir == "none":
                return

            if head_dir == "left":
                if primary_truck._20_cntr_1st_x > primary_truck._20_cntr_2rd_x:
                    primary_truck.f_container = primary_truck._20_cntr[1]
                    primary_truck.r_container = primary_truck._20_cntr[0]
                else:
                    primary_truck.f_container = primary_truck._20_cntr[0]
                    primary_truck.r_container = primary_truck._20_cntr[1]
            elif head_dir == "right":
                if primary_truck._20_cntr_1st_x > primary_truck._20_cntr_2rd_x:
                    primary_truck.f_container = primary_truck._20_cntr[0]
                    primary_truck.r_container = primary_truck._20_cntr[1]
                else:
                    primary_truck.f_container = primary_truck._20_cntr[1]
                    primary_truck.r_container = primary_truck._20_cntr[0]

        # 单箱，判断当前箱子是前还是后
        else:
            if det_res.truck_load_state.result in [TruckLoadState.FRONT_20, TruckLoadState.MIDDLE_20]:
                primary_truck.f_container = primary_truck._20_cntr[0]
            elif det_res.truck_load_state.result == TruckLoadState.REAR_20:
                primary_truck.r_container = primary_truck._20_cntr[0]

    def set_f_r_info(self, primary_truck: TruckPartPosition, det_res: TruckDetectResult):
        # 得到前后箱信息（单双箱20）
        if primary_truck._20_cntr:
            self._judge_f_r_container(det_res, primary_truck)
            if primary_truck.f_container and primary_truck.r_container:
                det_res.container_gap = (
                    abs(primary_truck.f_container.xywh[0] - primary_truck.r_container.xywh[0]) * 0.0158
                )
        elif det_res.truck_load_state.result in [TruckLoadState.LARGE_40, TruckLoadState.LARGE_45] and primary_truck.huge_cntr:
            primary_truck.f_container = primary_truck.huge_cntr[0]

        if primary_truck.f_container:
            det_res.container_pos["cntr1"].container_x = primary_truck.f_container.xywh[0]
            det_res.container_pos["cntr1"].container_y = primary_truck.f_container.xywh[1]

        if primary_truck.r_container:
            det_res.container_pos["cntr2"].container_x = primary_truck.r_container.xywh[0]
            det_res.container_pos["cntr2"].container_y = primary_truck.r_container.xywh[1]

    # endregion

    # region 计算角度
    def set_rad(self, primary_truck: TruckPartPosition, det_res: TruckDetectResult):
        if not primary_truck.car_front:
            return

        car, car_front = primary_truck.car, primary_truck.car_front[0]
        if primary_truck.car.xywh[0] - car_front.xywh[0] != 0:
            det_res.truck_t = math.atan((car.xywh[1] - car_front.xywh[1]) / (car.xywh[0] - car_front.xywh[0]))

        # 40尺：
        if primary_truck.huge_cntr:
            if primary_truck.huge_cntr[0].xywh[0] - car_front.xywh[0] != 0:
                det_res.container_pos["cntr1"].container_t = math.atan(
                    (primary_truck.huge_cntr[0].xywh[1] - car_front.xywh[1])
                    / (primary_truck.huge_cntr[0].xywh[0] - car_front.xywh[0])
                )

        # 20尺 前箱是cntr1
        if len(primary_truck._20_cntr) >= 1:
            if primary_truck.f_container and primary_truck.f_container.xywh[0] - car_front.xywh[0] != 0:
                det_res.container_pos["cntr1"].container_t = math.atan(
                    (primary_truck.f_container.xywh[1] - car_front.xywh[1])
                    / (primary_truck.f_container.xywh[0] - car_front.xywh[0])
                )
            if primary_truck.r_container and primary_truck.r_container.xywh[0] - car_front.xywh[0] != 0:
                det_res.container_pos["cntr2"].container_t = math.atan(
                    (primary_truck.r_container.xywh[1] - car_front.xywh[1])
                    / (primary_truck.r_container.xywh[0] - car_front.xywh[0])
                )

    # endregion
