from datetime import datetime
import os
from queue import Empty, Queue
import threading
import time
from typing import Optional

from gitlab import Any
from matplotlib import pyplot as plt

import numpy as np

from algl_spreader_collision_detect_package.data_base import LaserDetectResult

class LaserSaveService:
    def __init__(self, debug_save_root):
        self.debug_save_root = debug_save_root
        self.image_queue = Queue(maxsize=10)  # 异步存储图像队列
        self.image_save_thread = None  # 图像保存线程
        self.running = threading.Event()
        
        # 正式存数据路径（参考叠偏节点）
        self.collision_save_root = "/data/rtg_pic"

    def start(self):
        """启动图像保存服务"""
        if self.image_save_thread is None and not self.running.is_set():
            self.running.set()
            self.image_save_thread = threading.Thread(target=self._image_worker)
            self.image_save_thread.start()

    def stop(self):
        """停止图像保存服务"""
        if self.image_save_thread is not None and self.running.is_set():
            self.running.clear()
            self.image_save_thread.join()
            self.image_save_thread = None

    def _image_worker(self):
        """图像保存工作线程"""
        while self.running.is_set():
            try:
                data: LaserDetectResult = self.image_queue.get(timeout=0.02)
                start_time = time.time()
                pref = "unknown"
                if data.side_stop_signal > 0:
                    pref = "side_stop"
                elif data.lower_stop_signal > 0:
                    pref = "lower_stop"
                elif data.side_limit_signal > 0:
                    pref = "side_limit"
                elif data.lower_limit_signal > 0:
                    pref = "lower_limit"
                else:
                    pref = "unknown"

                self._debug_save_npy(data.device_id, data.points, data.hoist_height, pref)
                # self._debug_save_image(data.device_id, data.points)
                end_time = time.time()
                # print(f"Debug image for device {data.device_id} took {end_time - start_time} seconds")
            except Empty:
                continue
            except Exception:
                print("error in image service worker")
                continue

    def _debug_save_image(self, device_id, points):
        """
        可视化单帧激光数据。
        """
        plt.figure(figsize=(6, 6))
        plt.scatter(points[:, 0], points[:, 1], c='blue', cmap='viridis', s=0.5)
        plt.title(f"Device {device_id}")
        plt.axis('equal')
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")

        save_path = os.path.join(self.debug_save_root, f"laser_{device_id}.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()  # 关闭图像以防内存泄漏

    def _debug_save_image_full(self, device_id, full_points, subset_points):
        """
        可视化两组点云，其中 subset_points 是 full_points 的子集。
        full_points：n*d numpy数组，背景点
        subset_points：m*d numpy数组，需要高亮显示
        """
        fig, ax = plt.subplots(figsize=(6, 6))

        # 背景点
        ax.scatter(full_points[:, 0], full_points[:, 1], c='blue', s=0.5, label='Full points')

        # 子集点
        ax.scatter(subset_points[:, 0], subset_points[:, 1], c='red', s=5, label='Subset points')

        ax.set_aspect('equal', adjustable='box')

        # ============================
        # 关键：设置十字坐标轴
        # ============================
        # X 轴穿过 y=0
        ax.spines['bottom'].set_position(('data', 0))
        # Y 轴穿过 x=0
        ax.spines['left'].set_position(('data', 0))

        # 隐藏原右、上边框
        ax.spines['right'].set_color('none')
        ax.spines['top'].set_color('none')

        # 把 ticks 调整到下和左
        ax.xaxis.set_ticks_position('bottom')
        ax.yaxis.set_ticks_position('left')

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title("Subset Points in Full Point Cloud")
        ax.legend()

        save_path = os.path.join(self.debug_save_root, f"laser_{device_id}.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # 保存 or 显示
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)

    def _debug_save_npy(self, device_id, points, hoist_height, pref="unknown"):
        now = datetime.now()
        current_date = now.strftime("%Y-%m-%d_%H")
        current_time = now.strftime("%H_%M_%S") + f"_{now.microsecond // 1000:03d}"
        # 路径格式：debug_save_root/YYYY-MM-DD_H/device_id/laser_deviceid_HH_MM_SS_mmm.npy
        file_name = f"laser_{device_id}_{current_time}_({str(hoist_height)}M).npy"
        save_path = os.path.join(self.debug_save_root, current_date, pref, str(device_id), file_name)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path, points)

    def save(self, data: LaserDetectResult) -> None:
        """保存图像（debug模式）"""
        try:
            try:
                self.image_queue.get_nowait()
            except Exception:
                pass
            self.image_queue.put(data, timeout=0.002)
        except Exception as e:
            print(f"error saving data: {e}")
    
    def _save_collision_npy(self, device_id: int, points: np.ndarray, hoist_height: float, pref: str):
        """
        保存防打保龄检测数据（npy格式，类似_debug_save_npy，但保存到正式路径）
        Args:
            device_id: 设备ID
            points: 点云数据（已合并前后帧）
            hoist_height: 吊具高度
            pref: 信号类型前缀（side_stop, lower_stop等）
        """
        now = datetime.now()
        current_date = now.strftime("%Y-%m-%d")
        current_time = now.strftime("%H_%M_%S") + f"_{now.microsecond // 1000:03d}"
        
        # 路径格式：/data/rtg_pic/日期/algl_spreader_collision_detect_package/信号类型/设备ID/
        save_dir = os.path.join(self.collision_save_root, current_date, 
                                "algl_spreader_collision_detect_package", 
                                pref, str(device_id))
        os.makedirs(save_dir, exist_ok=True)
        
        # 文件名格式：laser_deviceid_HH_MM_SS_mmm_(hoist_heightM).npy（类似debug格式）
        file_name = f"laser_{device_id}_{current_time}_({str(hoist_height)}M).npy"
        save_path = os.path.join(save_dir, file_name)
        np.save(save_path, points)