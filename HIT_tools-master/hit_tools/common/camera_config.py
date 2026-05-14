"""
相机配置管理模块
提供相机内参加载、管理和畸变校正功能。
相机 ID<->名称 映射在启动时由 constants 从 device_mapping 加载一次，
本模块直接使用 ALL_CAMERA_MAPPING / ID_TO_CAMERA，无需再读映射表。
"""
import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, List
import re
import cv2

from .constants import ALL_CAMERA_MAPPING, ID_TO_CAMERA
from .device_scanner import DeviceScanner


@dataclass
class CameraIntrinsics:
    """相机内参数据类"""
    camera: str  # 相机名称，如 'C4'
    matrix: np.ndarray  # 3x3 内参矩阵
    dist_coeffs: np.ndarray  # 畸变系数
    
    def to_dict(self) -> dict:
        """转换为字典格式"""
        return {
            'camera': self.camera,
            'matrix': self.matrix.tolist(),
            'dist_coeffs': self.dist_coeffs.tolist()
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'CameraIntrinsics':
        """从字典创建"""
        return cls(
            camera=data['camera'],
            matrix=np.array(data['matrix'], dtype=np.float32),
            dist_coeffs=np.array(data['dist_coeffs'], dtype=np.float32)
        )
    
    def is_valid(self) -> bool:
        """检查内参是否有效"""
        return (self.matrix is not None and 
                self.matrix.size > 0 and 
                self.dist_coeffs is not None)


class CameraConfigManager:
    """
    相机配置管理器
    统一管理来自不同配置文件的相机内参
    支持从本地 common/config 目录或工作空间配置目录加载
    """
    
    def __init__(self, config_type: str = 'local', workspace_root: str = None, 
                 use_local_config: bool = True):
        """
        初始化配置管理器
        
        Args:
            config_type: 配置类型 
                - 'local': 使用本地 common/config 目录的相机配置（默认）
                - 'side_safety', 'truck_detect' 等: 使用工作空间中的配置
            workspace_root: 工作空间根目录，默认自动检测
            use_local_config: 是否启用本地配置扫描
        """
        self.configs: Dict[str, CameraIntrinsics] = {}
        self.config_type = config_type
        self.use_local_config = use_local_config and config_type == 'local'
        
        # 初始化设备扫描器
        self.device_scanner = DeviceScanner(workspace_root, use_local_config=use_local_config)
        
        # 当前选中的设备
        self.current_device: Optional[str] = None
        self.config_file: Optional[str] = None
        
        # 相机ID映射（可根据配置类型调整）
        self.camera_mapping = ALL_CAMERA_MAPPING.copy()
        self.id_to_camera = ID_TO_CAMERA.copy()
    
    def get_available_devices(self) -> List[str]:
        """获取所有可用的设备编号列表"""
        if self.use_local_config:
            return self.device_scanner.get_local_camera_devices()
        return self.device_scanner.get_available_devices(self.config_type)
    
    def switch_device(self, device_id: str) -> bool:
        """
        切换到指定设备的配置
        
        Args:
            device_id: 设备编号，如 '652'
            
        Returns:
            是否切换成功
        """
        # 优先使用本地配置
        if self.use_local_config:
            config_path = self.device_scanner.get_local_camera_config(device_id)
        else:
            config_path = self.device_scanner.get_config_path(self.config_type, device_id)
        
        if config_path is None:
            print(f"设备 {device_id} 的配置文件不存在")
            return False
        
        self.current_device = device_id
        self.config_file = config_path
        self.configs.clear()
        self._load_from_file()
        return True
    
    def _load_from_file(self):
        """从配置文件加载相机内参"""
        if self.config_file is None:
            print("警告: 未指定配置文件")
            return
        
        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 移除导入语句，避免导入失败
            content = re.sub(
                r'^from\s+algorithms_package[^\n]*$',
                '# (import removed by config_util)',
                content,
                flags=re.MULTILINE
            )
            content = re.sub(
                r'^from\s+ament_index_python[^\n]*$',
                '# (import removed by config_util)',
                content,
                flags=re.MULTILINE
            )
            
            # 创建命名空间
            namespace = {
                'np': np,
                'numpy': np,
                'os': __import__('os'),
                'random': __import__('random'),
            }
            
            # 定义配置类的简化版本
            self._define_config_classes(namespace)
            
            # 执行配置文件
            exec(content, namespace)
            
            # 获取配置对象
            config_obj = namespace.get('config')
            if config_obj is None:
                print(f"警告: 配置文件中未找到 config 对象")
                return
            
            # 根据配置类型提取相机内参
            self._extract_camera_config(config_obj)
            
            print(f"已从 {self.config_file} 加载相机配置: {list(self.configs.keys())}")
            
        except Exception as e:
            print(f"加载配置文件失败: {e}")
            import traceback
            traceback.print_exc()
    
    def _define_config_classes(self, namespace: dict):
        """定义配置类的简化版本，用于解析配置文件"""
        exec("""
class AlglSideSafetyConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class SideSafetyLiftLidarConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class AlglTruckDetectConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class AlglCameraConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class AlglStackLandDetectConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class AlglGantryCollisionConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class AlglGantryPositionConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

def get_package_share_directory(pkg_name):
    return f"/opt/ros/humble/share/{pkg_name}"
""", namespace)
    
    def _extract_camera_config(self, config_obj):
        """从配置对象提取相机内参"""
        # 尝试不同的属性名
        possible_attrs = ['CAMERA_CONFIG', 'CAMERA_INTRINSICS']
        
        camera_config = None
        for attr in possible_attrs:
            if hasattr(config_obj, attr):
                camera_config = getattr(config_obj, attr)
                break
        
        if camera_config is None:
            print("警告: 配置文件中未找到相机内参配置")
            return
        
        # 解析相机配置
        for cam_key, data in camera_config.items():
            # cam_key 可能是相机名 (如 'C4') 或 ID (如 '15')
            cam_name = cam_key
            if cam_key in self.id_to_camera:
                cam_name = self.id_to_camera[cam_key]
            
            matrix = data.get('matrix')
            dist_coeffs = data.get('dist_coeffs')
            
            if matrix is not None and hasattr(matrix, 'size') and matrix.size > 0:
                # 确保 dist_coeffs 格式正确
                # 实际项目中 dist_coeffs 是 1xN 的 2D 数组，需要保持这个格式
                if dist_coeffs is not None:
                    dist_coeffs = np.array(dist_coeffs, dtype=np.float32)
                    # 确保是连续的数组（OpenCV 要求）
                    if not dist_coeffs.flags['C_CONTIGUOUS']:
                        dist_coeffs = np.ascontiguousarray(dist_coeffs)
                    # 如果是 1D，reshape 成 1xN；如果已经是 2D，确保是 1xN 格式
                    if dist_coeffs.ndim == 1:
                        dist_coeffs = dist_coeffs.reshape(1, -1)
                    elif dist_coeffs.shape[0] != 1:
                        # 如果是 Nx1，转置成 1xN
                        dist_coeffs = dist_coeffs.reshape(1, -1)
                
                self.configs[cam_name] = CameraIntrinsics(
                    camera=cam_name,
                    matrix=np.array(matrix, dtype=np.float32),
                    dist_coeffs=dist_coeffs
                )
    
    def get_config(self, camera_name: str) -> Optional[CameraIntrinsics]:
        """获取相机配置"""
        return self.configs.get(camera_name)
    
    def get_camera_id(self, camera_name: str) -> str:
        """获取相机ID"""
        return self.camera_mapping.get(camera_name, '')
    
    def undistort_image(self, image: np.ndarray, camera_name: str) -> Optional[np.ndarray]:
        """
        对图像进行畸变校正
        
        Args:
            image: 输入图像
            camera_name: 相机名称（如 'C22'）
            
        Returns:
            畸变校正后的图像，失败返回原图
        """
        from .image_utils import undistort_image
        
        config = self.get_config(camera_name)
        if config is None:
            print(f"警告: 未找到相机 {camera_name} 的配置")
            return image
        
        # 使用相机名和设备号作为缓存键
        cache_key = f"{self.current_device}_{camera_name}"
        # 传入相机名以便识别 C22 的特殊处理
        return undistort_image(image, config.matrix, config.dist_coeffs, cache_key, camera_name)
    
    def update_config(self, camera_name: str, matrix: np.ndarray, dist_coeffs: np.ndarray):
        """更新相机配置"""
        self.configs[camera_name] = CameraIntrinsics(
            camera=camera_name,
            matrix=matrix,
            dist_coeffs=dist_coeffs
        )
    
    def save_to_file(self) -> bool:
        """保存配置到文件"""
        if self.config_file is None:
            print("警告: 未指定配置文件，无法保存")
            return False
        
        import os
        if not os.path.exists(self.config_file):
            print(f"警告: 配置文件不存在: {self.config_file}")
            return False
        
        try:
            # 读取原始文件
            with open(self.config_file, 'r', encoding='utf-8') as f:
                original_content = f.read()
            
            # 对于每个相机，更新配置
            new_content = original_content
            
            for cam_name, config in self.configs.items():
                cam_id = self.camera_mapping.get(cam_name)
                if not cam_id:
                    continue
                
                # 生成新的矩阵字符串
                matrix_str = self._format_matrix(config.matrix)
                dist_str = self._format_dist(config.dist_coeffs)
                
                # 查找并替换相应的配置块
                pattern = rf"'{cam_id}':\s*\{{\s*'camera':\s*'[^']*',\s*'matrix':\s*np\.array\(\[\[[^\]]+\],\s*\[[^\]]+\],\s*\[[^\]]+\]\],\s*dtype=np\.float32\),\s*'dist_coeffs':\s*np\.array\(\[\[[^\]]+\]\],\s*dtype=np\.float32\)\s*\}}"
                
                replacement = f"'{cam_id}': {{\n                'camera': '{cam_name}',\n                'matrix': {matrix_str},\n                'dist_coeffs': {dist_str}\n            }}"
                
                new_content = re.sub(pattern, replacement, new_content, flags=re.DOTALL)
            
            # 写入文件
            with open(self.config_file, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            print(f"配置已保存到: {self.config_file}")
            return True
            
        except Exception as e:
            print(f"保存配置失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _format_matrix(self, matrix: np.ndarray) -> str:
        """格式化内参矩阵为字符串"""
        rows = []
        for i in range(3):
            row = ", ".join(f"{float(x):.8e}" for x in matrix[i])
            rows.append(f"[{row}]")
        return f"np.array([{rows[0]},\n                                          {rows[1]},\n                                          {rows[2]}], dtype=np.float32)"
    
    def _format_dist(self, dist_coeffs: np.ndarray) -> str:
        """格式化畸变系数为字符串"""
        d = dist_coeffs.reshape(-1)
        row = ", ".join(f"{float(x):.8e}" for x in d[:5])
        return f"np.array([[{row}]], dtype=np.float32)"
    
    def reload(self):
        """重新加载配置"""
        self.configs.clear()
        self._load_from_file()
