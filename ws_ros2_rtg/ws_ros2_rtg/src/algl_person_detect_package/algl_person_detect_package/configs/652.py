from algorithms_package.configs.algl_config_base import AlglPersonDetectConfig
import numpy as np

# T652版本堆场人员检测配置
# 相机配置 - 包含line_points用于高度计算
SPREADER_CAMERA_INFO = {
    "12": {
        "camera": "C1",
        "area_code": 6,
        "detect_area": [1133, 396, 683, 426, 678, 698, 1624, 689, 1617, 404],
        "detect_area_segm": [],
        "line_points": [],  # C1不需要line_points
    },
    "13": {
        "camera": "C2",
        "area_code": 6,
        "detect_area": [958, 786, 959, 1062, 1410, 1071, 1844, 1063, 1849, 796],
        "detect_area_segm": [],
        "line_points": [],  # C2不需要line_points
    },
    "15": {
        "camera": "C4",
        "area_code": 6,
        "detect_area": [],  # 动态计算
        "detect_area_segm": [
            (15, [905, 445, 1920, 445, 1920, 755, 905, 755]),
            (10, [870, 340, 1920, 340, 1920, 785, 870, 785]),
            (5, [770, 70, 1920, 70, 1920, 870, 770, 870]),
            (0, [650, 0, 1920, 0, 1920, 960, 650, 960]),
        ],
        "line_points": [1208, 0, 1273, 513, 1222, 561, 1181, 825, 1542, 1080],
    },
    "16": {
        "camera": "C5",
        "area_code": 6,
        "detect_area": [],  # 动态计算
        "detect_area_segm": [
            (15, [0, 390, 1065, 390, 1065, 695, 0, 695]),   # h >= 15 时的区域坐标
            (10, [0, 280, 1100, 280, 1100, 720, 0, 720]),   # h >= 10 时的区域坐标
            (5, [0, 10, 1200, 10, 1200, 805, 0, 805]),      # h >= 5 时的区域坐标
            (0, [0, 0, 1310, 0, 1310, 910, 0, 910]),        # h >= 0 时的区域坐标
        ],
        "line_points": [683, 0, 654, 477, 694, 508, 757, 770, 385, 1080],
    },
    "17": {
        "camera": "C6",
        "area_code": 6,
        "detect_area": [],  # 动态计算
        "detect_area_segm": [
            (15, [0, 315, 1040, 315, 1040, 625, 0, 625]),  # h >= 15 时的区域坐标
            (10, [0, 285, 1075, 285, 1075, 725, 0, 725]),    # h >= 10 时的区域坐标
            (5, [0, 200, 1175, 200, 1175, 1000, 0, 1000]),   # h >= 5 时的区域坐标
            (0, [0, 110, 1290, 110, 1290, 1080, 0, 1080]),   # h >= 0 时的区域坐标
        ],
        "line_points": [322, 0, 728, 296, 670, 566, 612, 612, 652, 1080],
    },
    "18": {
        "camera": "C7",
        "area_code": 6,
        "detect_area": [],  # 动态计算
        "detect_area_segm": [
            (15, [905, 315, 1920, 315, 1920, 615, 905, 615]),   # h >= 15 时的区域坐标
            (10, [870, 285, 1920, 285, 1920, 725, 870, 725]),   # h >= 10 时的区域坐标
            (5, [770, 200, 1920, 200, 1920, 1000, 770, 1000]),  # h >= 5 时的区域坐标
            (0, [650, 95, 1920, 95, 1920, 1080, 650, 1080]),    # h >= 0 时的区域坐标
        ],
        "line_points": [1596, 0, 1189, 290, 1243, 564, 1275, 596, 1241, 1080],
    },
}

# 高度计算参数 - 用于动态计算检测区域
HEIGHT_CALCULATION_PARAMS = {
    '15': {  # C4
        'x_coeffs': [-0.5656, 21.62, 765.9],  # x = -0.5656*h^2 + 21.62*h + 765.9
        'y1_coeffs': [-1.953, 77.16, -262.9],  # y1 = -1.953*h^2 + 77.16*h - 262.9
        'y2_coeffs': [0.6923, -26.19, 968.6]  # y2 = 0.6923*h^2 - 26.19*h + 968.6
    },
    '16': {  # C5
        'x_coeffs': [0.7599, -28.27, 1229],  # x = 0.7599*h^2 - 28.27*h + 1229
        'y1_coeffs': [-1.894, 75.9, -297.5],  # y1 = -1.894*h^2 + 75.9*h - 297.5
        'y2_coeffs': [0.6993, -26.56, 936.8] # y2 = 0.6993*h^2 - 26.56*h + 936.8
    },
    '17': {  # C6
        'x_coeffs': [0.6263, -24.04, 1172],  # x = 0.6263*h^2 - 24.04*h + 1172
        'y1_coeffs': [-0.5586, 21.76, 160.5],  # y1 = -0.5586*h^2 + 21.76*h + 160.5
        'y2_coeffs':  [1.981, -78.95, 1383]  # y2 = 1.981*h^2 - 78.95*h + 1383
    },
    '18': {  # C7
        'x_coeffs': [-0.5537, 21.48, 776],  # x = -0.5537*h^2 + 21.48*h + 776
        'y1_coeffs': [-0.5371, 21.22, 149.5],  # y1 = -0.5371*h^2 + 21.22*h + 149.5
        'y2_coeffs': [2.023, -80.01, 1374]  # y2 = 2.023*h^2 - 80.01*h + 1374
    }
}

# 默认高度值
DEFAULT_HEIGHT = 20.8  # 吊具起升高度，单位m

# 模型路径配置 - T652版本使用
MODEL_PATHS = {
    'det_model_highview': 'person_highview_v8s.pt',  # 检测模型
    'det_model_lowview': '',  # 低视角检测模型（未使用）
    'cls_model': 'person_classify_v8s.pt'  # 分类模型
}

# 大车区域人员检测配置（俯视摄像头）
GANTRY_CAMERA_INFO = {
    # C8 - 相机19（俯视）
    '19': {
        'area_code': [5, 8],  # 集卡车道和电气房内侧
        'detect_area': [
            [752, 568, 1470, 558, 2104, 581, 2107, 789, 752, 801],    # 电气房内侧，车道线之间的区域
            [755, 786, 2108, 775, 2107, 883, 755, 889]     # 电气房内侧，大车与车道线之间的区域
        ]
    },
    # C9 - 相机20（俯视）
    '20': {
        'area_code': [5, 8],  # 集卡车道和电气房内侧
        'detect_area': [
            [480, 569, 1125, 565, 1763, 591, 1763, 827, 476, 787],    # 电气房内侧，车道线之间的区域
            [1761, 806, 476, 765, 474, 897, 1761, 936]     # 电气房内侧，大车与车道线之间的区域
        ]
    },
    # C22 - 相机38
    '38': {
        'area_code': [5, 8],  # 集卡车道和电气房内侧
        'detect_area': [
            [1, 860, 1203, 751, 2718, 734, 3838, 794, 3840, 1340, 2949, 1468, 1901, 1517, 849, 1491, 1, 1394],  # 电气房内侧，车道线之间的区域
            [6, 1354, 895, 1457, 1918, 1488, 2901, 1445, 3840, 1305, 3840, 1862, 0, 1880]         # 电气房内侧，大车与车道线之间的区域
        ]
    },
    # C23 - 相机39
    '39': {
        'area_code': [7],  # 电气房外侧
        'detect_area': [
            [0, 412, 364, 344, 887, 310, 1447, 312, 1959, 350, 2396, 414, 2559, 467, 2559, 0, 0, 0]
        ]
    }
}

# 俯视角相机列表（用于入侵检测）
OVERHEAD_CAMERAS = ['C1', 'C2', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9']

# 入侵检测配置
INVASION_CONFIG = {
    'track_history_length': 25,  # 跟踪历史长度
    'invasion_distance_min': 50,  # 入侵检测最小距离
    'invasion_distance_max': 200,  # 入侵检测最大距离
    'invasion_movement_threshold': 10,  # 入侵移动阈值
    'invasion_confidence_threshold': 0.7  # 入侵检测置信度阈值
}

# 绘制配置
DRAW_CONFIG = {
    'detection_area_color': (0, 255, 0),  # 检测区域边界颜色 (BGR)
    'detection_area_thickness': 3,  # 检测区域边界线宽
    'person_bbox_color': (0, 0, 255),  # 人员检测框颜色 (BGR)
    'person_bbox_thickness': 2,  # 人员检测框线宽
    'invasion_text_color': (0, 0, 255),  # 入侵检测文字颜色 (BGR)
    'invasion_text_thickness': 3,  # 入侵检测文字线宽
    'invasion_text_scale': 2.0,  # 入侵检测文字大小
    'font': 'FONT_HERSHEY_COMPLEX'  # 字体类型
}

# 指定区域过滤
BORDER_EREAS_FILTER = {
    #相机38
    '38': {
        0.7: [
            [0, 860, 100, 860, 100, 1880, 0, 1880],          # 左边界区域
            [3739, 840, 3839, 840, 3839, 1862, 3739, 1862]   # 右边界区域
        ]
    },
    #相机39
    '39': {
        0.7 :[
            [0, 0, 100, 0, 0, 412, 100, 412],    # 左边界区域
            [2459, 0, 2559, 0, 2559, 467, 2459, 467]    # 右边界区域
        ]
    }
}

# 指定区域过滤高度
BORDER_HEIGHT_FILTER = {
    #相机19
    '19': {
         0.65: [20.0]
    },
    #相机20
    '20': {
        0.65: [20.0]
    },
}

#吊具高度+面积过滤
LIFT_HEIGHT_AREA_DEVICE_ID = [15, 16, 17, 18]
LIFT_HEIGHT_AREA = {
    1: {
        'max_height': 20,
        'min_height': 16,
        'filter_area': [2800, 800]
    },
    2: {
        'max_height': 16,
        'min_height': 12,
        'filter_area': [5000, 1450]
    },
    3: {
        'max_height': 12,
        'min_height': 8,
        'filter_area': [11300, 2800]
    }, 
    4: {
        'max_height': 8,
        'min_height': 3,
        'filter_area': [80000, 8000]
    },
}

# 创建配置对象
config = AlglPersonDetectConfig(
    DEBUG=False,
    LOG_SAVE_DIR="./node_logs/algl_person_detect_node/debug_data/",
    LOG_SINK="./node_logs/algl_person_detect_node/algl_person_detect_node.log",
    LOG_LEVEL="INFO",
    GANTRY_CAMERA_INFO=GANTRY_CAMERA_INFO,
    SPREADER_CAMERA_INFO=SPREADER_CAMERA_INFO,
    OVERHEAD_CAMERAS=OVERHEAD_CAMERAS,
    INVASION_CONFIG=INVASION_CONFIG,
    DRAW_CONFIG=DRAW_CONFIG,
    BORDER_EREAS_FILTER=BORDER_EREAS_FILTER,
    BORDER_HEIGHT_FILTER=BORDER_HEIGHT_FILTER,
    LIFT_HEIGHT_AREA=LIFT_HEIGHT_AREA,
    LIFT_HEIGHT_AREA_DEVICE_ID=LIFT_HEIGHT_AREA_DEVICE_ID,
    # T652版本特有配置
    HEIGHT_CALCULATION_PARAMS=HEIGHT_CALCULATION_PARAMS,
    DEFAULT_HEIGHT=DEFAULT_HEIGHT,
    MODEL_PATHS=MODEL_PATHS
)
# 兼容性函数 - 保持向后兼容
def get_c4_info(h):
    if h < 3.8:
        detect_area = [0, 0, 1920, 0, 1920, 1080, 0, 1080]
    else:
        x = -1.628 * (h**2) + 65.42 * h + 187.7   # x坐标
        y1 = -1.989 * (h**2) + 88.57 * h - 639.2  # y1坐标
        y2 = 0.8163 * (h**2) - 43.35 * h + 1446  # y2坐标
        x = min(max(0, x), 1920)
        y1 = min(max(0, y1), 1080) 
        y2 = min(max(0, y2), 1080)  
        detect_area = [x, y1, 1920, y1, 1920, y2, x, y2]
        detect_area = list(map(int, detect_area))
    return detect_area

def get_c5_info(h):
    if h < 3.8:
        detect_area = [0, 0, 1920, 0, 1920, 1080, 0, 1080]
    else:
        x = 1.136 * (h**2) - 50.17 * h + 1658   # x坐标
        y1 = -1.301 * (h ** 2) + 66.14 * h - 521  # y1坐标
        y2 = 0.9643 * (h ** 2) - 48.07 * h + 1444  # y2坐标
        x = min(max(0, x), 1920)
        y1 = min(max(0, y1), 1080) 
        y2 = min(max(0, y2), 1080)  
        detect_area = [0, y1, x, y1, x, y2, 0, y2]
        detect_area = list(map(int, detect_area))
    return detect_area

def get_c6_info(h):
    if h < 3.8:
        detect_area = [0, 0, 1920, 0, 1920, 1080, 0, 1080]
    else:
        x = 1.855 * (h**2) - 74.64 * h + 1839   # x坐标
        y1 = -0.8962 * (h ** 2) + 46.13 * h - 373.3  # y1坐标
        y2 = 2.007 * (h ** 2) - 90.63 * h + 1765  # y2坐标
        x = min(max(0, x), 1920)
        y1 = min(max(0, y1), 1080) 
        y2 = min(max(0, y2), 1080)  
        detect_area = [0, y1, x, y1, x, y2, 0, y2]
        detect_area = list(map(int, detect_area))
    return detect_area

def get_c7_info(h):
    if h < 3.8:
        detect_area = [0, 0, 1920, 0, 1920, 1080, 0, 1080]
    else:
        x = -2.11 * (h**2) + 80.18 * h + 95.98   # x坐标
        y1 = -1.01 * (h**2) + 50.08 * h - 420.3    # y1坐标
        y2 = 1.928 * (h**2) - 87.31 * h + 1723     # y2坐标
        x = min(max(0, x), 1920)
        y1 = min(max(0, y1), 1080) 
        y2 = min(max(0, y2), 1080)  
        detect_area = [x, y1, 1920, y1, 1920, y2, x, y2]
        detect_area = list(map(int, detect_area))
    return detect_area

def get_area(camera_id, height):
    cameras_info_spreader = {
                '12': {'camera': 'C1', 'area_code': 6, 'detect_area': [1168, 163, 568, 227, 553, 923, 1804, 929, 1774, 197]},
                '13': {'camera': 'C2', 'area_code': 6, 'detect_area': [833, 565, 830, 1261, 1412, 1295, 1983, 1255, 1995, 587]},
                '15': {'camera': 'C4', 'area_code': 6, 'detect_area': get_c4_info(height)},
                '16': {'camera': 'C5', 'area_code': 6, 'detect_area': get_c5_info(height)},
                '17': {'camera': 'C6', 'area_code': 6, 'detect_area': get_c6_info(height)},
                '18': {'camera': 'C7', 'area_code': 6, 'detect_area': get_c7_info(height)}
            }

    area_code = cameras_info_spreader[camera_id]['area_code']
    detect_area = np.array(cameras_info_spreader[camera_id]['detect_area']).reshape(-1, 2)
    return area_code, detect_area
