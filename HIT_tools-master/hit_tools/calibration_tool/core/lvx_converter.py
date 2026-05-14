"""
LVX/LVX2 文件转换模块
将 Livox 雷达录制的 LVX 文件转换为 PCD 点云文件
"""

import numpy as np
import open3d as o3d
import os
import struct
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Callable


@dataclass
class LvxFrame:
    """单帧点云数据"""
    points: np.ndarray  # Nx3 或 Nx4 (含反射率)
    timestamp: float = 0.0
    reflectivity: Optional[np.ndarray] = None


class LvxConverter:
    """LVX/LVX2 文件转换器"""
    
    def __init__(self):
        self.frames: List[LvxFrame] = []
        self.lidar_sn: str = ""
        
    def convert_lvx(self, file_path: str, frame_num: int = 20, 
                    progress_callback: Optional[Callable[[int, int], None]] = None) -> List[LvxFrame]:
        """
        转换 LVX 文件（旧版格式）
        
        Args:
            file_path: LVX 文件路径
            frame_num: 合并的帧数
            progress_callback: 进度回调函数 (current, total)
            
        Returns:
            帧列表
        """
        self.frames = []
        
        with open(file_path, 'rb') as rf:
            d = rf.read()
            
        FSIZE = len(d)
        Idx = 28
        DeviceCount = d[Idx]
        Idx += 1
        self.lidar_sn = d[Idx:Idx+16].decode(errors='ignore').strip('\x00')
        
        Idx = Idx + 59 * DeviceCount
        points_queue = deque(maxlen=frame_num)
        list1 = []
        b = 0
        
        while Idx < FSIZE:
            nxt = int.from_bytes(d[Idx+8:(Idx+16)], 'little')
            Idx = Idx + 24
            b += 1
            
            while Idx < nxt:
                dtype = d[Idx+10]
                Idx = Idx + 19
                
                if dtype == 6:
                    # 陀螺仪数据，跳过
                    Idx = Idx + 24
                elif dtype == 2:
                    # 点云数据
                    for i in range(96):
                        B2D_X = int.from_bytes(d[Idx:Idx+4], 'little', signed=True)
                        B2D_Y = 0 - int.from_bytes(d[Idx+4:Idx+8], 'little', signed=True)
                        B2D_Z = int.from_bytes(d[Idx+8:Idx+12], 'little', signed=True)
                        reflectivity = d[Idx+12]
                        
                        if not B2D_X + B2D_Y + B2D_Z == 0 and B2D_X + B2D_Y + B2D_Z < 1e6:
                            list1.append([B2D_X / 1000.0, B2D_Y / 1000.0, B2D_Z / 1000.0, reflectivity])
                        Idx = Idx + 14
                else:
                    pass
            
            if list1:
                OutData = np.array(list1)
                list1 = []
                
                frame = LvxFrame(
                    points=OutData[:, :3],
                    reflectivity=OutData[:, 3].astype(np.uint8)
                )
                points_queue.append(frame)
                
                if b % frame_num == 0:
                    # 合并多帧
                    all_points = np.vstack([f.points for f in points_queue])
                    all_reflectivity = np.concatenate([f.reflectivity for f in points_queue])
                    
                    merged_frame = LvxFrame(
                        points=all_points,
                        reflectivity=all_reflectivity
                    )
                    self.frames.append(merged_frame)
                    
                    if progress_callback:
                        progress_callback(len(self.frames), -1)
        
        return self.frames
    
    def convert_lvx2(self, file_path: str, frame_num: int = 20,
                     progress_callback: Optional[Callable[[int, int], None]] = None) -> List[LvxFrame]:
        """
        转换 LVX2 文件（新版格式）
        
        Args:
            file_path: LVX2 文件路径
            frame_num: 合并的帧数
            progress_callback: 进度回调函数
            
        Returns:
            帧列表
        """
        self.frames = []
        
        with open(file_path, 'rb') as f:
            data = f.read()
        
        # 解析公共头
        signature = data[0:16].decode(errors='ignore')
        if not signature.startswith('livox_tech'):
            raise ValueError(f"无效的LVX2文件签名: {signature}")
        
        magic_code = struct.unpack('<L', data[20:24])[0]
        if magic_code != 0xAC0EA767:
            raise ValueError(f"无效的魔数: {hex(magic_code)}")
        
        # 解析私有头
        idx = 24
        device_count = data[idx + 4]
        idx += 5
        
        # 解析设备信息
        for i in range(device_count):
            self.lidar_sn = data[idx:idx+16].decode(errors='ignore').strip('\x00')
            idx += 63
        
        # 解析帧数据
        points_queue = deque(maxlen=frame_num)
        frame_count = 0
        
        while idx < len(data):
            # 帧头
            if idx + 24 > len(data):
                break
                
            current_offset = struct.unpack('<Q', data[idx:idx+8])[0]
            next_offset = struct.unpack('<Q', data[idx+8:idx+16])[0]
            frame_index = struct.unpack('<Q', data[idx+16:idx+24])[0]
            
            if next_offset <= current_offset:
                break
                
            frame_size = next_offset - current_offset
            idx += 24
            
            # 解析包数据
            frame_points = []
            frame_reflectivity = []
            end_idx = idx + frame_size - 24
            
            while idx < end_idx and idx + 27 <= len(data):
                # 包头
                data_type = data[idx + 17]
                length = struct.unpack('<L', data[idx + 18:idx + 22])[0]
                idx += 27
                
                if data_type == 1:
                    # 14字节点格式
                    data_length = 14
                elif data_type == 2:
                    # 8字节点格式
                    data_length = 8
                else:
                    idx += length
                    continue
                
                points_count = length // data_length
                
                for _ in range(points_count):
                    if idx + data_length > len(data):
                        break
                        
                    if data_type == 1:
                        x = struct.unpack('<l', data[idx:idx+4])[0] / 1000.0
                        y = struct.unpack('<l', data[idx+4:idx+8])[0] / 1000.0
                        z = struct.unpack('<l', data[idx+8:idx+12])[0] / 1000.0
                        reflectivity = data[idx + 12]
                    else:
                        x = struct.unpack('<h', data[idx:idx+2])[0] / 100.0
                        y = struct.unpack('<h', data[idx+2:idx+4])[0] / 100.0
                        z = struct.unpack('<h', data[idx+4:idx+6])[0] / 100.0
                        reflectivity = data[idx + 6]
                    
                    frame_points.append([x, y, z])
                    frame_reflectivity.append(reflectivity)
                    idx += data_length
            
            if frame_points:
                frame = LvxFrame(
                    points=np.array(frame_points),
                    reflectivity=np.array(frame_reflectivity, dtype=np.uint8)
                )
                points_queue.append(frame)
                frame_count += 1
                
                if frame_count % frame_num == 0:
                    all_points = np.vstack([f.points for f in points_queue])
                    all_reflectivity = np.concatenate([f.reflectivity for f in points_queue])
                    
                    merged_frame = LvxFrame(
                        points=all_points,
                        reflectivity=all_reflectivity
                    )
                    self.frames.append(merged_frame)
                    
                    if progress_callback:
                        progress_callback(len(self.frames), -1)
            
            idx = end_idx + 24 if idx < end_idx else idx
        
        return self.frames
    
    def convert_file(self, file_path: str, frame_num: int = 20,
                     progress_callback: Optional[Callable[[int, int], None]] = None) -> List[LvxFrame]:
        """
        自动检测文件格式并转换
        
        注意：很多LVX文件虽然有LVX2的magic code，但实际是旧版格式
        所以我们优先尝试LVX格式，失败后再尝试LVX2
        """
        # 先尝试读取文件头
        with open(file_path, 'rb') as f:
            header = f.read(100)
        
        signature = header[0:16].decode(errors='ignore')
        
        if 'livox_tech' not in signature:
            raise ValueError(f"不是有效的Livox文件: {signature}")
        
        # 检查文件格式特征
        # LVX格式: 位置28是DeviceCount，位置29+是16字节SN
        # LVX2格式: 位置24-27是duration，位置28是DeviceCount，位置29+是63字节设备信息
        
        # 读取位置28的DeviceCount
        device_count = header[28]
        
        # 尝试读取SN来验证格式
        # LVX格式: SN在位置29-44
        sn_lvx = header[29:45].decode(errors='ignore').strip('\x00')
        
        # 判断SN是否看起来合理（应该是字母数字组合）
        if device_count > 0 and device_count < 10 and sn_lvx and sn_lvx[0].isalnum():
            # 很可能是LVX格式，先尝试
            try:
                result = self.convert_lvx(file_path, frame_num, progress_callback)
                if result and len(result) > 0:
                    return result
            except Exception as e:
                print(f"LVX格式解析失败: {e}, 尝试LVX2格式...")
        
        # 尝试LVX2格式
        try:
            result = self.convert_lvx2(file_path, frame_num, progress_callback)
            if result and len(result) > 0:
                return result
        except Exception as e:
            print(f"LVX2格式解析失败: {e}")
        
        # 都失败了，再次尝试LVX格式（不捕获异常）
        return self.convert_lvx(file_path, frame_num, progress_callback)
    
    def save_frame_as_pcd(self, frame: LvxFrame, output_path: str, with_intensity: bool = True):
        """
        保存帧为PCD文件
        """
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(frame.points)
        
        if with_intensity and frame.reflectivity is not None:
            # 将反射率归一化到0-1作为颜色
            intensity_normalized = frame.reflectivity.astype(np.float64) / 255.0
            colors = np.column_stack([intensity_normalized, intensity_normalized, intensity_normalized])
            pcd.colors = o3d.utility.Vector3dVector(colors)
        
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        o3d.io.write_point_cloud(output_path, pcd)
        
    def get_frame_as_pcd(self, frame: LvxFrame) -> o3d.geometry.PointCloud:
        """
        将帧转换为Open3D点云对象
        """
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(frame.points)
        
        if frame.reflectivity is not None:
            intensity_normalized = frame.reflectivity.astype(np.float64) / 255.0
            colors = np.column_stack([intensity_normalized, intensity_normalized, intensity_normalized])
            pcd.colors = o3d.utility.Vector3dVector(colors)
        
        return pcd
