from datetime import datetime
import os
import time

import numpy as np
import open3d as o3d


class CachedPCDWriter:
    """
    缓存 PCD 写入器
    将点云数据缓存后批量保存为 PCD 文件
    """
    def __init__(
        self, 
        save_dir,
        cache_size_limit=100,          # 缓存数量阈值（达到则保存）
        cache_memory_limit=None,       # 缓存内存阈值（MB，达到则保存）
        time_group_minutes=1,          # 时间分组大小（分钟）
        file_prefix="lidar",
        auto_save_interval=60,         # 自动保存时间间隔（秒）
        save_format="binary"           # 保存格式: "binary" 或 "ascii"
    ):
        self.save_dir = save_dir
        self.cache_size_limit = cache_size_limit
        self.cache_memory_limit = cache_memory_limit
        self.time_group_minutes = time_group_minutes
        self.file_prefix = file_prefix
        self.auto_save_interval = auto_save_interval
        self.save_format = save_format
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 初始化缓存
        self.cache = {}  # {time_key: [{points, timestamp}]}
        self.cache_sizes = {}  # {time_key: 缓存数量}
        self.cache_memory = {}  # {time_key: 内存占用(MB)}
        self.last_save_time = time.time()
        
    def _get_time_key(self, timestamp=None):
        """获取当前时间所属的时间组key"""
        if timestamp is None:
            current_time = datetime.now()
        else:
            current_time = timestamp
            
        # 计算时间分组
        minute_group = (current_time.minute // self.time_group_minutes) * self.time_group_minutes
        time_key = current_time.strftime(f"%Y%m%d_%H{minute_group:02d}")
        return time_key
    
    def _calculate_memory(self, arr):
        """计算数组占用的内存（MB）"""
        return arr.nbytes / (1024 * 1024)
    
    def append(self, points: np.ndarray, timestamp=None, height=None):
        """
        追加点云数据到缓存
        :param points: numpy数组，形状为 (N, 3) 的点云数据
        :param timestamp: 时间戳，用于文件命名
        :param height: 可选的高度信息，用于文件命名
        """
        if timestamp is None:
            timestamp = datetime.now()
            
        time_key = self._get_time_key(timestamp)
        
        # 初始化缓存条目
        if time_key not in self.cache:
            self.cache[time_key] = []
            self.cache_sizes[time_key] = 0
            self.cache_memory[time_key] = 0.0
        
        # 添加数据到缓存
        self.cache[time_key].append({
            "points": points, 
            "timestamp": timestamp,
            "height": height
        })
        self.cache_sizes[time_key] += 1
        self.cache_memory[time_key] += self._calculate_memory(points)
        
        # 检查是否需要保存
        save_triggered = False
        
        # 检查数量阈值
        if self.cache_size_limit and self.cache_sizes[time_key] >= self.cache_size_limit:
            self.save_cache(time_key)
            save_triggered = True
        
        # 检查内存阈值
        if self.cache_memory_limit and self.cache_memory[time_key] >= self.cache_memory_limit:
            self.save_cache(time_key)
            save_triggered = True
        
        # 检查时间间隔
        if time.time() - self.last_save_time >= self.auto_save_interval:
            self.save_all_cache()
            save_triggered = True
        
        return save_triggered
    
    def save_cache(self, time_key):
        """保存指定时间组的缓存到磁盘"""
        if time_key not in self.cache or len(self.cache[time_key]) == 0:
            return
        
        # 获取缓存数据
        cached_data = self.cache[time_key]
        
        # 创建时间组目录
        time_group_dir = os.path.join(self.save_dir, time_key)
        os.makedirs(time_group_dir, exist_ok=True)
        
        saved_count = 0
        for item in cached_data:
            points = item["points"]
            timestamp = item["timestamp"]
            height = item.get("height")
            
            # 构建文件名
            ts_str = timestamp.strftime("%H%M%S_%f")[:-3]  # 精确到毫秒
            if height is not None:
                # 高度格式化为2位小数
                height_str = f"h{height:.2f}".replace(".", "_")
                file_name = f"{self.file_prefix}_{ts_str}_{height_str}.pcd"
            else:
                file_name = f"{self.file_prefix}_{ts_str}.pcd"
            file_path = os.path.join(time_group_dir, file_name)
            
            # 保存为 PCD 文件
            self._save_pcd(points, file_path)
            saved_count += 1
        
        # 清理缓存
        del self.cache[time_key]
        del self.cache_sizes[time_key]
        del self.cache_memory[time_key]
        
        # 更新最后保存时间
        self.last_save_time = time.time()
        
        print(f"保存缓存到目录: {time_group_dir} | 文件数量: {saved_count}")
        
        return time_group_dir
    
    def _save_pcd(self, points: np.ndarray, file_path: str):
        """
        保存点云数据为 PCD 文件
        :param points: numpy数组，形状为 (N, 3)
        :param file_path: 保存路径
        """
        # 创建 Open3D 点云对象
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        
        # 保存为 PCD 文件
        write_ascii = self.save_format == "ascii"
        o3d.io.write_point_cloud(file_path, pcd, write_ascii=write_ascii)
    
    def save_all_cache(self):
        """保存所有缓存数据到磁盘"""
        time_keys = list(self.cache.keys())
        for time_key in time_keys:
            self.save_cache(time_key)
    
    def get_cache_status(self):
        """获取缓存状态信息"""
        status = {
            "total_time_groups": len(self.cache),
            "time_groups": {},
            "total_cached": 0,
            "total_memory": 0.0
        }
        
        for time_key in self.cache:
            status["time_groups"][time_key] = {
                "count": self.cache_sizes[time_key],
                "memory_mb": round(self.cache_memory[time_key], 2),
                "frames": len(self.cache[time_key])
            }
            status["total_cached"] += self.cache_sizes[time_key]
            status["total_memory"] += self.cache_memory[time_key]
        
        status["total_memory"] = round(status["total_memory"], 2)
        return status
    
    def close(self):
        """关闭时保存所有缓存"""
        self.save_all_cache()

