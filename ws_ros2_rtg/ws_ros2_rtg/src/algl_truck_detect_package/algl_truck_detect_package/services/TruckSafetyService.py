import os
from algl_truck_detect_package.data_objects import (
    TruckDetectResult,
    TruckGuidPosResult,
)
import cv2
import numpy as np
from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig
from algl_truck_detect_package.utils.common_util import get_spreader_size, is_out_camera_blind_spot
from sensor_device_interfaces.msg import PlcMsg


class TruckSafetService:
    def __init__(self, cid: str, config: AlglTruckDetectConfig) -> None:
        self.work_area = config.WORK_AREA
        self.class_colors = config.CLASS_COLOR
        self.DEBUG = config.DEBUG

    def truck_safety_process(
        self, cid: str, img: np.ndarray, plc_info: PlcMsg, det_res: TruckDetectResult, guid_pos: TruckGuidPosResult
    ):
        """
        安全逻辑处理
        """
        # 全程判断车头是否在吊具作业区域内
        det_res.anti_truck_cabin_smash = 1 if self._is_head_in_danger(cid, img, plc_info, guid_pos) else 0

    def _is_head_in_danger(self, cid: str, img: np.ndarray, plc_info: PlcMsg, guid_pos: TruckGuidPosResult) -> bool:
        indanger_area = False
        if is_out_camera_blind_spot(plc_info, cid):
            spreader_size = get_spreader_size(plc_info, cid)
            work_area = self.work_area
            for car in guid_pos.car_list:
                if car.car_front:
                    car_front = car.car_front[0]
                    if self.DEBUG:
                        self._draw_spreader_work_area(img, cid, car_front.p1p2, spreader_size)
                    x_target_l = work_area[cid][spreader_size][0]
                    x_target_r = work_area[cid][spreader_size][1]
                    truck_head_border_l = car_front.xywh[0] - int(car_front.xywh[2] / 2)
                    truck_head_border_r = car_front.xywh[0] + int(car_front.xywh[2] / 2)
                    if (x_target_l < truck_head_border_l < x_target_r) or (
                        x_target_l < truck_head_border_r < x_target_r
                    ):
                        indanger_area = True
                        break

            self.indanger_area = indanger_area
            return self.indanger_area
        else:
            return False

    # 绘制车头和吊具作业区域
    def _draw_spreader_work_area(self, img: np.ndarray, cid: str, p1p2: tuple[int, int, int, int], spreader_size: str):
        save_dir = f"./debug_img_save/cabin_smash/"
        os.makedirs(save_dir, exist_ok=True)

        work_area = self.work_area
        x_left = work_area[cid][spreader_size][0]
        x_right = work_area[cid][spreader_size][1]
        debug_img = cv2.rectangle(img, (p1p2[0], p1p2[1]), (p1p2[2], p1p2[3]), self.class_colors["car_front"], 5)

        cv2.line(debug_img, (x_left, 0), (x_left, debug_img.shape[0] - 1), (255, 255, 0), 5)
        cv2.line(debug_img, (x_right, 0), (x_right, debug_img.shape[0] - 1), (255, 255, 0), 5)

        cv2.putText(debug_img, "work_area_left", (x_left - 10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
        cv2.putText(debug_img, "work_area_right", (x_right + 10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        cv2.imwrite(os.path.join(save_dir, f"{cid}_cabin_smash.jpg"), debug_img)
