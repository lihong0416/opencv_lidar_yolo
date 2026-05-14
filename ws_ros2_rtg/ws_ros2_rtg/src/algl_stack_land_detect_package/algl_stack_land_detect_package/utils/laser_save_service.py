import os
from queue import Empty, Queue
import threading
import time
from datetime import datetime

import cv2
from matplotlib import pyplot as plt

import numpy as np
import open3d as o3d
from algl_stack_land_detect_package.data_base import ContrainerStackDetectResult

class LaserSaveService:
    def __init__(self, debug_save_root):
        self.debug_save_root = debug_save_root
        self.image_queue = Queue(maxsize=10)  # 异步存储图像队列
        self.image_save_thread = None  # 图像保存线程
        self.running = threading.Event()
        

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
                data: ContrainerStackDetectResult = self.image_queue.get(timeout=0.02)
                current_time = time.localtime()
                for device_id, detect_result in data.detect_results.items():
                    self._debug_save_image_full(device_id, detect_result.points, detect_result.filtered_points, current_time)
                    self._debug_save_npy(device_id, detect_result.points, current_time)
                    # self._debug_save_pcd(device_id, detect_result.points, current_time)
            except Empty:
                continue
            except Exception:
                print("error in image service worker")
                continue

    def _debug_save_image(self, device_id, points, current_time):
        """
        可视化单帧激光数据。
        """
        plt.figure(figsize=(6, 6))
        plt.scatter(points[:, 0], points[:, 1], c=points[:, 2], cmap='viridis', s=0.5)
        plt.title(f"Device {device_id}")
        plt.axis('equal')
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")

        current_time_str = time.strftime("%Y-%m-%d_%H%M%S", current_time)   
        save_path = os.path.join(self.debug_save_root, current_time_str, f"laser_{device_id}.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()  # 关闭图像以防内存泄漏

    def _debug_save_image_full(self, device_id, full_points, subset_points, current_time):
        """
        可视化两组点云，其中 subset_points 是 full_points 的子集。
        full_points：n*d numpy数组，背景点
        subset_points：m*d numpy数组，需要高亮显示
        """
        plt.figure(figsize=(6, 6))
        
        # 绘制背景点
        plt.scatter(full_points[:, 0], full_points[:, 1], c='blue', s=0.5, label='Full points')
        
        # 绘制子集点
        plt.scatter(subset_points[:, 0], subset_points[:, 1], c='red', s=5, label='Subset points')
        
        plt.title(f"Device {device_id}")
        plt.axis('equal')
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.legend()
        
        current_time_str = time.strftime("%Y-%m-%d_%H%M%S", current_time)   
        save_path = os.path.join(self.debug_save_root, current_time_str, f"laser_{device_id}_full.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

    def _debug_save_npy(self, device_id, points, current_time):
        current_time_str = time.strftime("%Y-%m-%d_%H%M%S", current_time)
        save_path = os.path.join(self.debug_save_root, current_time_str, f"laser_{device_id}.npy")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path, points)

    def _debug_save_pcd(self, device_id, points):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        current_time = time.strftime("%Y-%m-%d_%H%M%S", time.localtime())
        save_path = os.path.join(self.debug_save_root, current_time, f"laser_{device_id}.pcd")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        o3d.io.write_point_cloud(save_path, pcd)

    def save(self, data: ContrainerStackDetectResult) -> None:
        """保存图像（debug模式）"""
        try:
            try:
                self.image_queue.get_nowait()
            except Exception:
                pass
            self.image_queue.put(data, timeout=0.002)
        except Exception as e:
            print(f"error saving data: {e}")
    
    def save_stack_offset_npy(self, data: ContrainerStackDetectResult) -> None:
        """
        保存叠偏npy数据
        保存路径：/data/rtg_pic/日期/stack_land_laser/YYYYMMDD_HHMMSS_mmm/
        文件名：laser_{device_id}.npy
        同一次叠偏的所有设备数据保存在同一个时间戳文件夹下
        """
        try:
            now = datetime.now()
            current_date = now.strftime("%Y-%m-%d")
            # 时间戳格式：YYYYMMDD_HHMMSS_mmm
            timestamp_str = now.strftime("%Y%m%d_%H%M%S") + f"_{now.microsecond // 1000:03d}"
            
            # 创建保存目录：/data/rtg_pic/日期/stack_land_laser/时间戳/
            save_dir = os.path.join(self.debug_save_root, current_date, "stack_land_laser", timestamp_str)
            os.makedirs(save_dir, exist_ok=True)
            
            # 保存每个设备的点云数据
            for device_id, detect_result in data.detect_results.items():
                if detect_result.points is not None and len(detect_result.points) > 0:
                    # 文件名格式：laser_{device_id}.npy
                    file_name = f"laser_{device_id}.npy"
                    save_path = os.path.join(save_dir, file_name)
                    np.save(save_path, detect_result.points)
                    print(f"保存叠偏数据: {save_path}")
        except Exception as e:
            print(f"error saving stack offset npy data: {e}")