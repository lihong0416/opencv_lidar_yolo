"""
设备 ID 与名称映射表
从 common/config/device_mapping.csv 加载，支持可配置（一般不变，仅记录 id 与 name）。
启动时加载一次，供各配置工具及节点解析相机/雷达等配置时使用。
"""
import os
import csv
from typing import Dict, Tuple, Optional

# 映射表文件相对本模块的位置
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_MAPPING_PATH = os.path.join(_CURRENT_DIR, 'config', 'device_mapping.csv')

# 内存缓存：加载一次
_camera_id_to_name: Optional[Dict[str, str]] = None
_camera_name_to_id: Optional[Dict[str, str]] = None
_all_id_to_name: Optional[Dict[str, str]] = None
_all_name_to_id: Optional[Dict[str, str]] = None


def _load_csv(path: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """从 CSV 读取 id,name，返回 (id_to_name, name_to_id)。id 统一为字符串。"""
    id_to_name: Dict[str, str] = {}
    name_to_id: Dict[str, str] = {}
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid = row.get('id', '').strip()
            name = row.get('name', '').strip()
            if vid and name:
                id_to_name[vid] = name
                name_to_id[name] = vid
    return id_to_name, name_to_id


def load_device_mapping(csv_path: str = None) -> bool:
    """
    加载设备映射表（启动时调用一次即可）。
    csv_path: 可选，不传则使用 common/config/device_mapping.csv。
    返回是否加载成功。
    """
    global _camera_id_to_name, _camera_name_to_id, _all_id_to_name, _all_name_to_id
    path = csv_path or _DEFAULT_MAPPING_PATH
    if not os.path.isfile(path):
        return False
    try:
        _all_id_to_name, _all_name_to_id = _load_csv(path)
        # 相机：名称为 C 开头的视为相机
        _camera_id_to_name = {k: v for k, v in _all_id_to_name.items() if v.startswith('C')}
        _camera_name_to_id = {v: k for k, v in _camera_id_to_name.items()}
        return True
    except Exception:
        return False


def get_camera_id_to_name() -> Dict[str, str]:
    """ID -> 相机名（如 '15' -> 'C4'）。若未加载过则先尝试从 CSV 加载。"""
    global _camera_id_to_name, _camera_name_to_id
    if _camera_id_to_name is None:
        if not load_device_mapping():
            _camera_id_to_name = {}
            _camera_name_to_id = {}
    return _camera_id_to_name.copy()


def get_camera_name_to_id() -> Dict[str, str]:
    """相机名 -> ID（如 'C4' -> '15'）。若未加载过则先尝试从 CSV 加载。"""
    global _camera_id_to_name, _camera_name_to_id
    if _camera_name_to_id is None:
        if not load_device_mapping():
            _camera_id_to_name = {}
            _camera_name_to_id = {}
    return _camera_name_to_id.copy()


def get_all_id_to_name() -> Dict[str, str]:
    """全部设备 ID -> 名称。"""
    global _all_id_to_name, _all_name_to_id
    if _all_id_to_name is None:
        if not load_device_mapping():
            _all_id_to_name = {}
            _all_name_to_id = {}
    return _all_id_to_name.copy()


def get_all_name_to_id() -> Dict[str, str]:
    """全部设备 名称 -> ID。"""
    global _all_id_to_name, _all_name_to_id
    if _all_name_to_id is None:
        if not load_device_mapping():
            _all_id_to_name = {}
            _all_name_to_id = {}
    return _all_name_to_id.copy()


def get_mapping_path() -> str:
    """返回默认映射表文件路径（便于界面显示或覆盖）。"""
    return _DEFAULT_MAPPING_PATH


def reload_mapping(csv_path: str = None) -> bool:
    """重新加载映射表（例如配置界面修改后调用）。"""
    global _camera_id_to_name, _camera_name_to_id, _all_id_to_name, _all_name_to_id
    _camera_id_to_name = None
    _camera_name_to_id = None
    _all_id_to_name = None
    _all_name_to_id = None
    return load_device_mapping(csv_path)
