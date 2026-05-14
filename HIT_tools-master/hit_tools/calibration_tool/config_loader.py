"""
雷达标定工具配置加载
从 config_tools/common/config/calibration_tool_config.json 读取参数
"""
import os
import json

_CONFIG_TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG_PATH = os.path.join(_CONFIG_TOOLS_DIR, 'common', 'config', 'calibration_tool_config.json')

_DEFAULT = {"lvx_merge_frames": 20}


def get_calibration_tool_config():
    """返回配置字典，若文件不存在或解析失败则返回默认配置。"""
    if not os.path.isfile(_CONFIG_PATH):
        return _DEFAULT.copy()
    try:
        with open(_CONFIG_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        out = _DEFAULT.copy()
        out.update(data)
        return out
    except Exception:
        return _DEFAULT.copy()


def get_lvx_merge_frames():
    """返回 LVX 叠加帧数，默认 20。"""
    return get_calibration_tool_config().get("lvx_merge_frames", 20)
