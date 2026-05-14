"""
config_tools 公共模块包
提供各标定工具共享的功能组件
"""

from .device_mapping import (
    load_device_mapping,
    reload_mapping,
    get_camera_id_to_name,
    get_camera_name_to_id,
    get_all_id_to_name,
    get_all_name_to_id,
    get_mapping_path,
)

# 先加载一次映射表，再导入依赖该映射的 constants
load_device_mapping()

from .constants import (
    HIGHVIEW_CAMERA_MAPPING,
    SIDE_CAMERA_MAPPING,
    STACK_LAND_CAMERA_MAPPING,
    ALL_CAMERA_MAPPING,
    ID_TO_CAMERA,
    SIDE_CAMERA_BOX_COMBINATIONS,
    BOX_TYPES,
    DIRECTIONS,
    RESOLUTION_2K_WIDTH,
    RESOLUTION_2K_HEIGHT,
    RESOLUTION_4K_WIDTH,
    RESOLUTION_4K_HEIGHT,
    get_camera_display_list,
    get_valid_box_types_for_side_camera,
    get_camera_display_name,
    get_camera_from_display_name,
)

from .camera_config import (
    CameraIntrinsics,
    CameraConfigManager,
)

from .device_scanner import (
    DeviceScanner,
    get_workspace_root,
    get_common_config_dir,
)

from .image_utils import (
    ImageUndistorter,
    undistort_image,
    check_resolution_2k,
    load_image_safe,
)

from .theme import (
    apply_ttk_theme,
    get_tk_canvas_bg,
    get_tk_placeholder_fg,
    get_tk_accent_fg,
    get_tk_error_fg,
    get_pyqt5_stylesheet,
)

__all__ = [
    # Device mapping (ID<->name，可配置，启动时加载一次)
    'load_device_mapping',
    'reload_mapping',
    'get_camera_id_to_name',
    'get_camera_name_to_id',
    'get_all_id_to_name',
    'get_all_name_to_id',
    'get_mapping_path',
    # Constants
    'HIGHVIEW_CAMERA_MAPPING',
    'SIDE_CAMERA_MAPPING',
    'STACK_LAND_CAMERA_MAPPING',
    'ALL_CAMERA_MAPPING',
    'ID_TO_CAMERA',
    'SIDE_CAMERA_BOX_COMBINATIONS',
    'BOX_TYPES',
    'DIRECTIONS',
    'RESOLUTION_2K_WIDTH',
    'RESOLUTION_2K_HEIGHT',
    'RESOLUTION_4K_WIDTH',
    'RESOLUTION_4K_HEIGHT',
    'get_camera_display_list',
    'get_valid_box_types_for_side_camera',
    'get_camera_display_name',
    'get_camera_from_display_name',
    # Camera config
    'CameraIntrinsics',
    'CameraConfigManager',
    # Device scanner
    'DeviceScanner',
    'get_workspace_root',
    'get_common_config_dir',
    # Image utils
    'ImageUndistorter',
    'undistort_image',
    'check_resolution_2k',
    'load_image_safe',
    # Theme（统一配色）
    'apply_ttk_theme',
    'get_tk_canvas_bg',
    'get_tk_placeholder_fg',
    'get_tk_accent_fg',
    'get_tk_error_fg',
    'get_pyqt5_stylesheet',
]
