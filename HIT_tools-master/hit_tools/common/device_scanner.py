"""
设备扫描模块
扫描工作空间中的配置文件，识别可用设备
"""
import os
import re
import glob
from typing import Dict, List, Optional

from .constants import CONFIG_PATHS


def get_workspace_root() -> str:
    """
    获取工作空间根目录
    从当前文件位置向上推导
    """
    # config_tools/common/device_scanner.py -> 工作空间根目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_tools_dir = os.path.dirname(current_dir)
    workspace_root = os.path.dirname(config_tools_dir)
    return workspace_root


def get_common_config_dir() -> str:
    """
    获取 common/config 目录路径
    这是本地相机配置文件存放位置
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(current_dir, 'config')


class DeviceScanner:
    """
    设备扫描器
    扫描各配置目录下的设备配置文件
    支持本地 common/config 目录和工作空间配置目录
    """
    
    def __init__(self, workspace_root: str = None, use_local_config: bool = True):
        """
        初始化设备扫描器
        
        Args:
            workspace_root: 工作空间根目录，默认自动检测
            use_local_config: 是否优先使用 common/config 目录的配置文件
        """
        if workspace_root is None:
            workspace_root = get_workspace_root()
        
        self.workspace_root = workspace_root
        self.use_local_config = use_local_config
        self.local_config_dir = get_common_config_dir()
        
        # 缓存各类型的可用设备
        # {config_type: {device_id: file_path}}
        self._device_cache: Dict[str, Dict[str, str]] = {}
        
        # 本地相机配置缓存 {device_id: file_path}
        self._local_camera_config_cache: Dict[str, str] = {}
        
        # 扫描本地配置
        if use_local_config:
            self._scan_local_camera_configs()
    
    def _scan_local_camera_configs(self):
        """扫描本地 common/config 目录下的相机配置文件"""
        if not os.path.isdir(self.local_config_dir):
            return
        
        # 匹配 XXX_camera_config.py 格式
        pattern = os.path.join(self.local_config_dir, '*_camera_config.py')
        for file_path in glob.glob(pattern):
            filename = os.path.basename(file_path)
            match = re.match(r'^(\d+)_camera_config\.py$', filename)
            if match:
                device_id = match.group(1)
                self._local_camera_config_cache[device_id] = file_path
        
        if self._local_camera_config_cache:
            print(f"扫描到本地相机配置: {sorted(self._local_camera_config_cache.keys())}")
    
    def get_local_camera_config(self, device_id: str) -> Optional[str]:
        """
        获取本地相机配置文件路径
        
        Args:
            device_id: 设备编号，如 '654'
            
        Returns:
            配置文件路径，不存在则返回 None
        """
        return self._local_camera_config_cache.get(device_id)
    
    def get_local_camera_devices(self) -> List[str]:
        """获取本地相机配置的所有设备列表"""
        return sorted(self._local_camera_config_cache.keys())
    
    def get_config_dir(self, config_type: str) -> Optional[str]:
        """
        获取指定配置类型的目录路径
        
        Args:
            config_type: 配置类型 ('side_safety', 'truck_detect', etc.)
            
        Returns:
            配置目录的绝对路径，不存在则返回 None
        """
        relative_path = CONFIG_PATHS.get(config_type)
        if relative_path is None:
            return None
        
        full_path = os.path.join(self.workspace_root, relative_path)
        if os.path.isdir(full_path):
            return full_path
        return None
    
    def scan_devices(self, config_type: str, pattern: str = r'^(\d+)\.py$') -> Dict[str, str]:
        """
        扫描指定配置类型的设备
        
        Args:
            config_type: 配置类型
            pattern: 文件名匹配模式，默认匹配 XXX.py 格式
            
        Returns:
            {设备编号: 文件路径} 字典
        """
        config_dir = self.get_config_dir(config_type)
        if config_dir is None:
            print(f"警告: 配置目录不存在: {config_type}")
            return {}
        
        devices = {}
        
        # 扫描 .py 文件
        py_files = glob.glob(os.path.join(config_dir, '*.py'))
        for file_path in py_files:
            filename = os.path.basename(file_path)
            match = re.match(pattern, filename)
            if match:
                device_id = match.group(1)
                devices[device_id] = file_path
        
        # 更新缓存
        self._device_cache[config_type] = devices
        
        if devices:
            print(f"扫描到 {config_type} 设备: {sorted(devices.keys())}")
        
        return devices
    
    def get_available_devices(self, config_type: str) -> List[str]:
        """
        获取指定配置类型的可用设备列表
        
        Args:
            config_type: 配置类型
            
        Returns:
            设备编号列表（已排序）
        """
        if config_type not in self._device_cache:
            self.scan_devices(config_type)
        
        return sorted(self._device_cache.get(config_type, {}).keys())
    
    def get_config_path(self, config_type: str, device_id: str) -> Optional[str]:
        """
        获取指定设备的配置文件路径
        
        Args:
            config_type: 配置类型
            device_id: 设备编号
            
        Returns:
            配置文件路径，不存在则返回 None
        """
        if config_type not in self._device_cache:
            self.scan_devices(config_type)
        
        return self._device_cache.get(config_type, {}).get(device_id)
    
    def get_all_config_types(self) -> List[str]:
        """获取所有支持的配置类型"""
        return list(CONFIG_PATHS.keys())
    
    def scan_all(self):
        """扫描所有配置类型的设备"""
        for config_type in CONFIG_PATHS.keys():
            self.scan_devices(config_type)
    
    def refresh(self, config_type: str = None):
        """
        刷新设备缓存
        
        Args:
            config_type: 指定刷新的配置类型，None 则刷新全部
        """
        if config_type is None:
            self._device_cache.clear()
            self.scan_all()
        else:
            if config_type in self._device_cache:
                del self._device_cache[config_type]
            self.scan_devices(config_type)


class MultiConfigDeviceScanner(DeviceScanner):
    """
    多配置设备扫描器
    支持同时管理多种配置类型的设备
    """
    
    def __init__(self, config_types: List[str], workspace_root: str = None):
        """
        初始化多配置扫描器
        
        Args:
            config_types: 需要扫描的配置类型列表
            workspace_root: 工作空间根目录
        """
        super().__init__(workspace_root)
        self.config_types = config_types
        
        # 扫描所有指定类型
        for ct in config_types:
            self.scan_devices(ct)
    
    def get_common_devices(self) -> List[str]:
        """获取所有配置类型都存在的设备（交集）"""
        if not self.config_types:
            return []
        
        device_sets = []
        for ct in self.config_types:
            devices = set(self.get_available_devices(ct))
            device_sets.append(devices)
        
        # 求交集
        common = device_sets[0]
        for ds in device_sets[1:]:
            common = common & ds
        
        return sorted(common)
    
    def get_any_devices(self) -> List[str]:
        """获取任意配置类型存在的设备（并集）"""
        all_devices = set()
        for ct in self.config_types:
            devices = self.get_available_devices(ct)
            all_devices.update(devices)
        
        return sorted(all_devices)
