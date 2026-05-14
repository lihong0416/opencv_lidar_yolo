"""
常量定义模块
包含相机映射、箱型、分辨率等常量。
相机 ID<->名称 优先从 common/config/device_mapping.csv 加载（启动时加载一次），
未配置或加载失败时使用下方内置默认映射。
"""

from . import device_mapping as _dm

# ==================== 相机映射 ====================

# 分组：仅定义“哪些相机名属于哪一类”，ID 由映射表提供
_HIGHVIEW_CAMERA_NAMES = ['C8', 'C9', 'C22']
_SIDE_CAMERA_NAMES = ['C14', 'C15', 'C16', 'C17']
_STACK_LAND_CAMERA_NAMES = ['C4', 'C5', 'C6', 'C7']  # 左下、右下、右上、左上
_GANTRY_COLLISION_CAMERA_NAMES = ['C18','C19','C20','C21']

# 内置默认（与 device_mapping.csv 一致，用于未配置或加载失败时）
_DEFAULT_CAMERA_NAME_TO_ID = {
    'C1': '12', 'C2': '13', 'C3': '14', 'C4': '15', 'C5': '16', 'C6': '17', 'C7': '18',
    'C8': '19', 'C9': '20', 'C10': '21', 'C11': '22', 'C12': '23', 'C13': '24',
    'C14': '25', 'C15': '26', 'C16': '27', 'C17': '28', 'C18': '29', 'C19': '30',
    'C20': '31', 'C21': '32', 'C22': '38', 'C23': '39',
}


def _build_camera_mappings():
    """启动时加载一次：优先从 device_mapping.csv，否则用默认；缺失项用默认补全。"""
    name_to_id = _dm.get_camera_name_to_id()
    if not name_to_id:
        name_to_id = _DEFAULT_CAMERA_NAME_TO_ID.copy()
    else:
        for k in (_HIGHVIEW_CAMERA_NAMES + _SIDE_CAMERA_NAMES + _STACK_LAND_CAMERA_NAMES + _GANTRY_COLLISION_CAMERA_NAMES):
            if k not in name_to_id and k in _DEFAULT_CAMERA_NAME_TO_ID:
                name_to_id[k] = _DEFAULT_CAMERA_NAME_TO_ID[k]
    id_to_camera = {v: k for k, v in name_to_id.items()}
    all_mapping = name_to_id.copy()

    highview = {k: name_to_id[k] for k in _HIGHVIEW_CAMERA_NAMES if k in name_to_id}
    side = {k: name_to_id[k] for k in _SIDE_CAMERA_NAMES if k in name_to_id}
    stack_land = {k: name_to_id[k] for k in _STACK_LAND_CAMERA_NAMES if k in name_to_id}
    gantry = {k: name_to_id[k] for k in _GANTRY_COLLISION_CAMERA_NAMES if k in name_to_id}

    return all_mapping, id_to_camera, highview, side, stack_land, gantry


(ALL_CAMERA_MAPPING, ID_TO_CAMERA,
 HIGHVIEW_CAMERA_MAPPING, SIDE_CAMERA_MAPPING,
 STACK_LAND_CAMERA_MAPPING, GANTRY_COLLISION_CAMERA_MAPPING) = _build_camera_mappings()


# ==================== 箱型配置 ====================

# 箱型列表
BOX_TYPES = ['20ft', '40ft', '45ft']

# 方向列表
DIRECTIONS = ['left', 'right']

# 侧面相机与箱型的有效组合
SIDE_CAMERA_BOX_COMBINATIONS = {
    'C14': ['40ft', '45ft'],  # C14 只能选 40ft, 45ft
    'C15': ['20ft'],          # C15 只能选 20ft
    'C16': ['20ft'],          # C16 只能选 20ft
    'C17': ['40ft', '45ft'],  # C17 只能选 40ft, 45ft
}


# ==================== 分辨率 ====================

# 2K分辨率标准
RESOLUTION_2K_WIDTH = 2560
RESOLUTION_2K_HEIGHT = 1440

# 4K分辨率标准
RESOLUTION_4K_WIDTH = 3840
RESOLUTION_4K_HEIGHT = 2160


# ==================== 配置文件路径 ====================

# 相对于工作空间根目录的配置路径
CONFIG_PATHS = {
    'side_safety': 'src/algl_side_safety_package/algl_side_safety_package/configs',
    'truck_detect': 'src/algl_truck_detect_package/algl_truck_detect_package/configs',
    'gantry_collision': 'src/algl_gantry_collision_detect_package/algl_gantry_collision_detect_package/configs',
    'stack_land': 'src/algl_stack_land_detect_package/algl_stack_land_detect_package/configs',
    'gantry_position': 'src/algl_gantry_position_package/algl_gantry_position_package/configs',
}


# ==================== 辅助函数 ====================

def get_camera_display_name(camera_name: str) -> str:
    """获取相机显示名称，格式: CXX(ID)"""
    camera_id = ALL_CAMERA_MAPPING.get(camera_name, '')
    if camera_id:
        return f"{camera_name}({camera_id})"
    return camera_name


def get_camera_from_display_name(display_name: str) -> str:
    """从显示名称提取相机名，格式: CXX(ID) -> CXX"""
    return display_name.split('(')[0]


def get_camera_display_list(camera_mapping: dict) -> list:
    """
    获取相机显示列表
    返回: [(显示名, 相机名), ...]
    """
    result = []
    for cam_name, cam_id in camera_mapping.items():
        display_name = f"{cam_name}({cam_id})"
        result.append((display_name, cam_name))
    return sorted(result, key=lambda x: x[1])


def get_valid_box_types_for_side_camera(camera_name: str) -> list:
    """获取侧面相机可选的箱型列表"""
    return SIDE_CAMERA_BOX_COMBINATIONS.get(camera_name, [])
