from datetime import datetime
import os
import time

import numpy as np


class CachedNPZWriter:
    def __init__(
        self, 
        save_dir,
        cache_size_limit=500,         # 缓存数量阈值（达到则保存）
        cache_memory_limit=None,       # 缓存内存阈值（MB，达到则保存）
        time_group_minutes=1,         # 时间分组大小（分钟）
        file_prefix="laser",
        auto_save_interval=60,        # 自动保存时间间隔（秒）
        compress=True
    ):
        self.save_dir = save_dir
        self.cache_size_limit = cache_size_limit
        self.cache_memory_limit = cache_memory_limit
        self.time_group_minutes = time_group_minutes
        self.file_prefix = file_prefix
        self.auto_save_interval = auto_save_interval
        self.compress = compress
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 初始化缓存
        self.cache = {}  # {time_key: [{arr,arr_name}]}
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
    
    def append(self, arr, arr_name, timestamp=None):
        """追加数据到缓存"""
        time_key = self._get_time_key(timestamp)
        
        # 初始化缓存条目
        if time_key not in self.cache:
            self.cache[time_key] = []
            self.cache_sizes[time_key] = 0
            self.cache_memory[time_key] = 0.0
        
        # 添加数据到缓存
        self.cache[time_key].append({"arr": arr, "arr_name": arr_name})
        self.cache_sizes[time_key] += 1
        self.cache_memory[time_key] += self._calculate_memory(arr)
        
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
        cached_arrays = self.cache[time_key]
        
        os.makedirs(self.save_dir, exist_ok=True)
        # 构建文件路径
        file_path = os.path.join(self.save_dir, f"{self.file_prefix}_{time_key}.npz")
        
        # 读取已有文件数据（如果存在）
        existing_arrays = {}
        if os.path.exists(file_path):
            try:
                existing_data = dict(np.load(file_path, allow_pickle=True))
                existing_arrays = {k: existing_data[k] for k in existing_data}
            except:
                existing_arrays = {}
        
        for item in cached_arrays:
            arr, arr_name = item["arr"], item["arr_name"]
            existing_arrays[arr_name] = arr

        # 保存到文件
        if self.compress:
            np.savez_compressed(file_path,** existing_arrays)
        else:
            np.savez(file_path,** existing_arrays)
        
        # 清理缓存
        del self.cache[time_key]
        del self.cache_sizes[time_key]
        del self.cache_memory[time_key]
        
        # 更新最后保存时间
        self.last_save_time = time.time()
        
        print(f"保存缓存到文件: {file_path} | 数据量: {len(cached_arrays)} | 总数量: {len(existing_arrays)}")
        
        return file_path
    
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
                "arrays": len(self.cache[time_key])
            }
            status["total_cached"] += self.cache_sizes[time_key]
            status["total_memory"] += self.cache_memory[time_key]
        
        status["total_memory"] = round(status["total_memory"], 2)
        return status
    
    def close(self):
        """关闭时保存所有缓存"""
        self.save_all_cache()