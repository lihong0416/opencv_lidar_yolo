from dataclasses import dataclass
from datetime import datetime
import os
from queue import Queue
import threading
import time
import traceback
from typing import Any, Optional

import cv2
import numpy as np

from algorithms_package.configs.algl_config_base import AlglStackLandDetectConfig
from loguru._logger import Logger as _Logger

from rtg_common_package.data_objects.enums.model_enum import ModelEnum

@dataclass
class DebugImageData:
    device_id: str
    img: Any = None
    model: ModelEnum | None = None
    union_time: float = 0.0
    bboxes: list[tuple[int, int, int, int]] | None = None
    up_corner: tuple = ()
    down_corner: tuple = ()
    lock_corner: tuple = ()
    line_corner: tuple = ()

class DebugService:
    def __init__(self, device_name_map: dict[int, str], config: AlglStackLandDetectConfig, logger: _Logger):
        self.device_name_map = device_name_map
        self.algl_config = config
        self.logger = logger
        
        self.save_debug_dir = "./debug_img_save/stack_land_v2"
        self.debug_image_queue: Queue = Queue(maxsize=10)
        
        self.debug_image_thread = threading.Thread(target=self._debug_image_saving_thread, daemon=True)

        self.merge_match = {
            15: [0, 1120, 680, 1360],
            16: [1120, 2240, 680, 1360],
            17: [1120, 2240, 0, 680],
            18: [0, 1120, 0, 680],
        }
        self.merge_img_wh = (2240, 1360)
        self.latest_merge_img = np.zeros((self.merge_img_wh[1], self.merge_img_wh[0], 3), dtype=np.uint8)
        self.latest_merge_devices: set[int] = set()
        # 记录最新一次合成图的时间戳，避免历史图过期后合成图被覆盖
        self.latest_merge_time_stamp: Optional[float] = None

        if self.algl_config.DEBUG:
            self.debug_image_thread.start()

    def _get_device_name(self, device_id: int) -> str:
        return self.device_name_map.get(device_id, f"device({device_id})")

    def append_image(self, debug_image_data: DebugImageData):
        try:
            if not self.algl_config.DEBUG:
                return
            
            if self.debug_image_queue.qsize() >= self.debug_image_queue.maxsize:
                _ = self.debug_image_queue.get_nowait()
            self.debug_image_queue.put_nowait(debug_image_data)
        except Exception as e:
            self.logger.debug(f"Failed to append debug image data: {traceback.format_exc()}")

    def _debug_image_saving_thread(self):
        while True:
            try:
                if self.debug_image_queue.empty():
                    time.sleep(0.01)
                
                debug_image_data = self.debug_image_queue.get()
                self._save_debug_image_data(debug_image_data)
            except Exception as e:
                self.logger.debug(f"Failed to save debug image data: {traceback.format_exc()}")

    def _save_debug_image_data(self, debug_image_data: DebugImageData):
        task_name = "none"
        device_id = debug_image_data.device_id
        img = debug_image_data.img
        union_time = debug_image_data.union_time
        lock_corner = debug_image_data.lock_corner
        line_corner = debug_image_data.line_corner
        up_corner = debug_image_data.up_corner
        down_corner = debug_image_data.down_corner
        bboxes = debug_image_data.bboxes

        if self.latest_merge_time_stamp is not None \
            and (time.time() - self.latest_merge_time_stamp) > 30.0 \
            and len(self.latest_merge_devices) > 0:
            self.latest_merge_devices.clear()
            self.latest_merge_img = np.zeros((self.merge_img_wh[1], self.merge_img_wh[0], 3), dtype=np.uint8)
            self.logger.debug("Latest merge image expired, cleared latest_merge_devices and reset latest_merge_img.")

        match debug_image_data.model:
            case ModelEnum.CNTR_CORNER_KPTS:
                task_name = "kpts"
            case ModelEnum.CNTR_LOCKS_DET:
                task_name = "pick"
            case ModelEnum.BOX_LINE_DET:
                task_name = "land"
            case _:
                task_name = "none"

        datetime_now = datetime.now().strftime("%Y_%m_%d_%H%M%S")
        if union_time > 0.0:
            datetime_now = datetime.fromtimestamp(union_time).strftime("%Y_%m_%d_%H%M%S")
        
        save_dir = os.path.join(self.save_debug_dir, f'{task_name}/{datetime_now}')
        os.makedirs(save_dir, exist_ok=True)
        
        img_pth = os.path.join(save_dir, f"{self._get_device_name(int(device_id))}.jpg")

        # 开底绘制检测box
        if task_name == "land" and bboxes is not None and len(bboxes) > 0:
            for bbox in bboxes:
                cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

        if len(up_corner) > 0:
            cv2.circle(img, (up_corner[0], up_corner[1]), radius=5, color=(255, 0, 0), thickness=-1)
        if len(down_corner) > 0:
            cv2.circle(img, (down_corner[0], down_corner[1]), radius=5, color=(0, 255, 0), thickness=-1)
        if len(lock_corner) > 0:
            cv2.circle(img, (lock_corner[0], lock_corner[1]), radius=5, color=(0, 0, 255), thickness=-1)
        if len(line_corner) > 0:
            cv2.circle(img, (line_corner[0], line_corner[1]), radius=5, color=(0, 255, 128), thickness=-1)
        
        cv2.imwrite(img_pth, img)

        if debug_image_data.device_id not in self.latest_merge_devices:
            self.latest_merge_img[self.merge_match[int(device_id)][2]:self.merge_match[int(device_id)][3],
                    self.merge_match[int(device_id)][0]:self.merge_match[int(device_id)][1]] = img[200:-200, 400:-400]
            self.latest_merge_devices.add(int(device_id))
            self.latest_merge_time_stamp = time.time()
        else:
            self.logger.debug(f"Device {device_id} already in latest_merge_devices, skipping merge for this image.")

        if len(self.latest_merge_devices) == len(self.merge_match.keys()):
            img_pth_merge = os.path.join(save_dir, f"img_merge.jpg")
            cv2.imwrite(img_pth_merge, self.latest_merge_img)
            self.latest_merge_devices.clear()
            self.latest_merge_img = np.zeros((self.merge_img_wh[1], self.merge_img_wh[0], 3), dtype=np.uint8)
            