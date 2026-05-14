from algorithms_package.configs.algl_config_base import AlglPersonDetectConfig
import numpy as np

SPREADER_CAMERA_INFO = {
    '12': {
        'camera': 'C1', 
        'area_code': 6, 
        'detect_area': [785, 676, 1729, 630, 2645, 647, 2648, 1408, 768, 1382],
        "detect_area_segm": [],
        'line_points': []  # C1不需要line_points
    },
    '13': {
        'camera': 'C2', 
        'area_code': 6, 
        'detect_area': [1025, 885, 2920, 876, 2925, 1574, 2014, 1583, 1021, 1580],
        "detect_area_segm": [],
        'line_points': []  # C2不需要line_points
    },
    '15': {
        'camera': 'C4', 
        'area_code': 6, 
        'detect_area': [],  # 动态计算
        "detect_area_segm": [
            (15, [840, 295, 1920, 295, 1920, 605, 840, 605]),
            (10, [805, 190, 1920, 190, 1920, 640, 805, 640]),
            (5, [710, 0, 1920, 0, 1920, 730, 710, 730]),
            (0, [610, 0, 1920, 0, 1920, 830, 610, 830])
        ],
        'line_points': [1130, 0, 1157, 352, 1122, 377, 1070, 662, 1670, 1080]
    },
    '16': {
        'camera': 'C5', 
        'area_code': 6, 
        'detect_area': [],  # 动态计算
        "detect_area_segm": [
            (15, [0, 300, 1105, 300, 1105, 615, 0, 615]),
            (10, [0, 190, 1140, 190, 1140, 645, 0, 645]),
            (5, [0, 0, 1250, 0, 1250, 735, 0, 735]),
            (0, [0, 0, 1375, 0, 1375, 825, 0, 825])
        ],
        'line_points': [760, 0, 748, 437, 788, 466, 857, 742, 427, 1080]
    },
    '17': {
        'camera': 'C6', 
        'area_code': 6, 
        'detect_area': [],  # 动态计算
        "detect_area_segm": [
            (15, [0, 440, 1105, 440, 1105, 760, 0, 760]),
            (10, [0, 410, 1140, 410, 1140, 870, 0, 870]),
            (5, [0, 320, 1250, 320, 1250, 1080, 0, 1080]),
            (0, [0, 220, 1380, 220, 1380, 1080, 0, 1080])
        ],
        'line_points': [310, 0, 858, 399, 804, 671, 759, 706, 787, 1080]
    },
    '18': {
        'camera': 'C7', 
        'area_code': 6, 
        'detect_area': [],  # 动态计算
        "detect_area_segm": [
            (15, [835, 475, 1920, 475, 1920, 790, 835, 790]),
            (10, [805, 450, 1920, 450, 1920, 895, 805, 895]),
            (5, [715, 365, 1920, 365, 1920, 1080, 715, 1080]),
            (0, [615, 275, 1920, 275, 1920, 1080, 615, 1080])
        ],
        'line_points': [1624, 0, 1071, 396, 1118, 672, 1152, 703, 1106, 1080]
    }
}

# 高度计算参数 - 用于动态计算检测区域
HEIGHT_CALCULATION_PARAMS = {
    '15': {  # C4
        'x_coeffs': [-1.88, 73.95, 16.52],  # x = -1.88*h^2 + 73.95*h + 16.52
        'y1_coeffs': [-1.69, 78.42, -730.7],  # y1 = -1.69*h^2 + 78.42*h - 730.7
        'y2_coeffs': [1.201, -57.04, 1400]  # y2 = 1.201*h^2 - 57.04*h + 1400
    },
    '16': {  # C5
        'x_coeffs': [1.962, -77.21, 1976],  # x = 1.962*h^2 - 77.21*h + 1976
        'y1_coeffs': [-1.363, 68.01, -585.4],  # y1 = -1.363*h^2 + 68.01*h - 585.4
        'y2_coeffs': [1.198, -56.47, 1462]  # y2 = 1.198*h^2 - 56.47*h + 1462
    },
    '17': {  # C6
        'x_coeffs': [1.906, -75.89, 1973],  # x = 1.906*h^2 - 75.89*h + 1973
        'y1_coeffs': [-1.182, 55.62, -351.4],  # y1 = -1.182*h^2 + 55.62*h - 351.4
        'y2_coeffs': [1.831, -84.39, 1822]  # y2 = 1.831*h^2 - 84.39*h + 1822
    },
    '18': {  # C7
        'x_coeffs': [-1.6, 66.14, 52.4],  # x = -1.6*h^2 + 66.14*h + 52.4
        'y1_coeffs': [-1.117, 53.2, -334.5],  # y1 = -1.117*h^2 + 53.2*h - 334.5
        'y2_coeffs': [1.66, -79.51, 1788]  # y2 = 1.66*h^2 - 79.51*h + 1788
    }
}

# 默认高度值
DEFAULT_HEIGHT = 20.8  # 吊具起升高度，单位m

# 模型路径配置 - T653_0919版本使用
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
            [256, 571, 686, 559, 1150, 562, 1631, 577, 1877, 591, 1882, 758, 1128, 767, 241, 770],    # 电气房内侧，车道线之间的区域
            [241, 760, 1149, 756, 1883, 748, 1885, 819, 1538, 834, 1006, 846, 563, 845, 241, 840]     # 电气房内侧，大车与车道线之间的区域
        ]
    },
    # C9 - 相机20（俯视）
    '20': {
        'area_code': [5, 8],  # 集卡车道和电气房内侧
        'detect_area': [
            [676, 627, 1036, 620, 1575, 616, 2009, 622, 2294, 632, 2291, 830, 1817, 829, 1479, 823, 1092, 813, 659, 794],    # 电气房内侧，车道线之间的区域
            [655, 783, 1267, 806, 1808, 807, 2298, 819, 2298, 900, 1901, 907, 1428, 897, 1001, 878, 653, 855]     # 电气房内侧，大车与车道线之间的区域
        ]
    },
    # C22 - 相机38
    '38': {
        'area_code': [5, 8],  # 集卡车道和电气房内侧
        'detect_area': [
            [0, 808, 1002, 737, 1917, 722, 2791, 748, 3839, 840, 3839, 1385, 3080, 1482, 1920, 1531, 777, 1468, 0, 1348],  # 电气房内侧，车道线之间的区域
            [0, 1314, 682, 1414, 1914, 1491, 3125, 1442, 3839, 1351, 3839, 1917, 0, 1885]         # 电气房内侧，大车与车道线之间的区域
        ]
    },
    # C23 - 相机39
    '39': {
        'area_code': [7],  # 电气房外侧
        'detect_area': [
            [1902, 363, 1253, 335, 538, 372, 0, 455, 0, 0, 2559, 0, 2559, 459]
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
            [0, 808, 100, 808, 100, 1885, 0, 1885],          # 左边界区域
            [3739, 840, 3839, 840, 3839, 1917, 3739, 1917]   # 右边界区域
        ]
    },
    #相机39
    '39': {
        0.7 :[
            [0, 0, 100, 0, 0, 455, 100, 455],    # 左边界区域
            [2459, 0, 2559, 0, 2559, 459, 2459, 459]    # 右边界区域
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
    LOG_SAVE_DIR="./node_logs/zalgl_person_detect_node/debug_data/",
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
    # T653_0919版本特有配置
    HEIGHT_CALCULATION_PARAMS=HEIGHT_CALCULATION_PARAMS,
    DEFAULT_HEIGHT=DEFAULT_HEIGHT,
    MODEL_PATHS=MODEL_PATHS
)
