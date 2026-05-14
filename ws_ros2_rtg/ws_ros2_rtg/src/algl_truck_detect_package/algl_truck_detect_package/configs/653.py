from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig
import random
import os
from ament_index_python import get_package_share_directory
class_name = ['20_cntr', 'car', 'car_board', 'car_front', 'forerunner', 
              'front_locks', 'huge_cntr', 'locks', 'outside_car_board', 
              'outside_locks', 'rear_locks', 'lock_button']
class_colors = {
    # 重点类：颜色非常亮、对比高
    'car':               (0,   0, 255),   # 纯红      - 极显眼
    'car_front':         (0, 255, 255),   # 黄        - 很亮，和红区分明显
    'car_board':         (255, 0, 255),   # 品红/紫   - 和红黄差异大
    'outside_car_board': (0, 165, 255),   # 橙        - 靠近黄但仍可区分

    # 其他类：保持一定区分度，但比重点类略“收敛”一点
    '20_cntr':           (255, 255, 0),   # 青
    'forerunner':        (255, 128, 0),   # 橙红
    'front_locks':       (128, 0, 255),   # 紫
    'huge_cntr':         (0, 255, 128),   # 黄绿
    'locks':             (255, 0, 128),   # 粉红
    'outside_locks':     (128, 255, 0),   # 黄绿偏暗
    'rear_locks':        (255, 255, 128), # 浅青
    'lock_button':       (128, 128, 255), # 淡紫蓝
}
config: AlglTruckDetectConfig = AlglTruckDetectConfig(
    DEBUG=False,
    LOG_SAVE_DIR=f"./node_logs/algl_truck_detect_node/debug_data/",
    LOG_SINK=f"./node_logs/algl_truck_detect_node/algl_truck_detect_node.log",
    LOG_LEVEL="INFO",
    CAR_OCR_CONFIG_C22={
        "ocr_det_config": os.path.join(
            get_package_share_directory("algorithms_package"),
            "configs",
            "car_num_det_c22.yml",
        ),
        "ocr_rec_config": os.path.join(
            get_package_share_directory("algorithms_package"),
            "configs",
            "car_num_en_PP-OCRv4_rec.yml",
        ),
    },
    CAR_OCR_CONFIG_C89={
        "ocr_det_config": os.path.join(
            get_package_share_directory("algorithms_package"),
            "configs",
            "car_num_det_c89.yml",
        ),
        "ocr_rec_config": os.path.join(
            get_package_share_directory("algorithms_package"),
            "configs",
            "car_num_en_PP-OCRv4_rec.yml",
        ),
    },
    sort_max_age=5,
    sort_min_hits=2,
    sort_iou_thresh=0.2,
    CNTR_SIZE={
        "19": {"40": 1002, "20": 470},
        "20": {"40": 1028, "20": 470},
        "38": {"40": 3400, "20": 1100},
    },
    DETECT_AREA={
        "38": [0, 0, 3530, 0, 3530, 1525, 0, 1525],
        "19": [0, 450, 2560, 540, 2560, 777, 0, 817],
        "20": [0, 560, 2560, 515, 2560, 925, 0, 830],
    },
    HAS_TRUCK_AREA={
        "38": [0, 0, 3530, 0, 3530, 1525, 0, 1525],
        "19": [0, 450, 1909, 517, 1915, 787, 0, 817],
        "20": [633, 552, 2560, 515, 2560, 925, 616, 851],
    },
    CAR_NUM_AREA = {
        "19":{'front':{'left':[335, 580, 650, 580, 650, 820, 335, 820],'right':[1281, 534, 1954, 554, 1982, 780, 1287, 791]},
              'rear':{'left':[750, 580, 1100, 580, 1100, 820, 750, 820],'right':[1682, 541, 2294, 564, 2298, 772, 1688, 782]},
              'center':{'left':[600, 580,900, 580, 900, 820, 600, 820],'right':[1338, 506, 2067, 539, 2088, 775, 1351, 795]}},
        "20":{'front':{'left':[150, 600, 935, 600, 935, 820, 150, 820],'right':[1519, 542, 2416, 526, 2403, 924, 1509, 889]},
              'rear':{'left':[],'right':[2504, 523, 2560, 510, 2560, 927, 2040, 907]},
              'center':{'left':[150, 600, 1200, 600, 1200, 820, 150, 820],'right':[1560, 551, 2560, 532, 2560, 930, 1560, 890]}}
    },
    # 防砸作业区域配置
    WORK_AREA = {
        '19':{
            '20':[870, 1378],
            '40':[614, 1615],
            '45':[536, 1677],
            },
        '20':{
            '20':[1171, 1679],
            '40':[951, 1977],
            '45':[882, 2080],
            },
        '38':{
            '20':[1100,2350],
            '40':[648, 2840],
            '45':[680, 3010],
        }
    },
    # 图像中定位中心
    CENTER_PARAMS={
        # '19': {'guid_c': 1490, 'trolley_c': 700},
        # '20': {'guid_c': 1000, 'trolley_c': 740},
        # '38': {'guid_c': 1745, 'trolley_c': 742}
        '19': {'guid_c': 1087, 'trolley_c': 700},
        '20': {'guid_c': 1439, 'trolley_c': 740},
        '38': {'guid_c': 1715, 'trolley_c': 742}
    },
    PICK_CENTER_PARAMS={
        '19': {'guid_c': 1087, 'trolley_c': 700},
        '20': {'guid_c': 1439, 'trolley_c': 740},
        # '38': {'guid_c': 1706, 'trolley_c': 579}
        '38': {'guid_c': 1706, 'trolley_c': 742}
    },
    # 引导偏移量参数
    OFFSET_PARAMS={
        ('19', 'drop', 'ITK', 'center', '20', 'left'): (0, 0),
        ('19', 'drop', 'ITK', 'center', '20', 'right'): (0, 0),
        ('19', 'drop', 'ITK', 'center', '40', 'left'): (-15, 0),
        ('19', 'drop', 'ITK', 'center', '40', 'right'): (0, 53.5),
        ('19', 'drop', 'ITK', 'center', '45', 'left'): (0, 0),
        ('19', 'drop', 'ITK', 'center', '45', 'right'): (0, 0),
        ('19', 'drop', 'ITK', 'front', None, 'left'): (0, 0),
        ('19', 'drop', 'ITK', 'front', None, 'right'): (-60.25, 58),
        ('19', 'drop', 'ITK', 'rear', None, 'left'): (0, 0),
        ('19', 'drop', 'ITK', 'rear', None, 'right'): (-28.25, 56.64),
        ('19', 'drop', 'OTK', 'center', '20', 'left'): (0, 0),
        ('19', 'drop', 'OTK', 'center', '20', 'right'): (0, 0),
        ('19', 'drop', 'OTK', 'center', '40', 'left'): (0, 25),
        ('19', 'drop', 'OTK', 'center', '40', 'right'): (0, 20),
        ('19', 'drop', 'OTK', 'center', '45', 'left'): (0, 0),
        ('19', 'drop', 'OTK', 'center', '45', 'right'): (0, 0),
        ('19', 'drop', 'OTK', 'front', None, 'left'): (0, 0),
        ('19', 'drop', 'OTK', 'front', None, 'right'): (-7, 0),
        ('19', 'drop', 'OTK', 'rear', None, 'left'): (0, 0),
        ('19', 'drop', 'OTK', 'rear', None, 'right'): (0, 0),
        
        ('19', 'pick', 'ITK', 'center', '20', 'left'): (0, 0),
        ('19', 'pick', 'ITK', 'center', '20', 'right'): (0, 0),
        ('19', 'pick', 'ITK', 'center', '40', 'left'): (-40, 43),
        ('19', 'pick', 'ITK', 'center', '40', 'right'): (-50, 82),
        ('19', 'pick', 'ITK', 'center', '45', 'left'): (0, 0),
        ('19', 'pick', 'ITK', 'center', '45', 'right'): (0, 0),
        ('19', 'pick', 'ITK', 'front', None, 'left'): (0, 0),
        ('19', 'pick', 'ITK', 'front', None, 'right'): (-74, 78.6),
        ('19', 'pick', 'ITK', 'rear', None, 'left'): (0, 0),
        ('19', 'pick', 'ITK', 'rear', None, 'right'): (-69, 74.68),
        ('19', 'pick', 'OTK', 'center', '20', 'left'): (0, 0),
        ('19', 'pick', 'OTK', 'center', '20', 'right'): (0, 0),
        ('19', 'pick', 'OTK', 'center', '40', 'left'): (-35, 35),
        ('19', 'pick', 'OTK', 'center', '40', 'right'): (-40, 0),
        ('19', 'pick', 'OTK', 'center', '45', 'left'): (0, 0),
        ('19', 'pick', 'OTK', 'center', '45', 'right'): (0, 0),
        ('19', 'pick', 'OTK', 'front', None, 'left'): (0, 0),
        ('19', 'pick', 'OTK', 'front', None, 'right'): (-52, 0),
        ('19', 'pick', 'OTK', 'rear', None, 'left'): (0, 0),
        ('19', 'pick', 'OTK', 'rear', None, 'right'): (-44, 8),
        
        ('20', 'drop', 'ITK', 'center', '20', 'left'): (0, 0),
        ('20', 'drop', 'ITK', 'center', '20', 'right'): (0, 0),
        ('20', 'drop', 'ITK', 'center', '40', 'left'): (0, -0),
        ('20', 'drop', 'ITK', 'center', '40', 'right'): (0, 35.5),
        ('20', 'drop', 'ITK', 'center', '45', 'left'): (0, 0),
        ('20', 'drop', 'ITK', 'center', '45', 'right'): (0, 0),
        ('20', 'drop', 'ITK', 'front', None, 'left'): (0, 0),
        ('20', 'drop', 'ITK', 'front', None, 'right'): (1.5, 40),
        ('20', 'drop', 'ITK', 'rear', None, 'left'): (0, 0),
        ('20', 'drop', 'ITK', 'rear', None, 'right'): (29, 32.64),
        ('20', 'drop', 'OTK', 'center', '20', 'left'): (0, 0),
        ('20', 'drop', 'OTK', 'center', '20', 'right'): (0, 0),
        ('20', 'drop', 'OTK', 'center', '40', 'left'): (0, -0),
        ('20', 'drop', 'OTK', 'center', '40', 'right'): (0, -0),
        ('20', 'drop', 'OTK', 'center', '45', 'left'): (0, 0),
        ('20', 'drop', 'OTK', 'center', '45', 'right'): (0, 0),
        ('20', 'drop', 'OTK', 'front', None, 'left'): (0, 0),
        ('20', 'drop', 'OTK', 'front', None, 'right'): (19, 0),
        ('20', 'drop', 'OTK', 'rear', None, 'left'): (0, 0),
        ('20', 'drop', 'OTK', 'rear', None, 'right'): (0, 0),
        
        ('20', 'pick', 'ITK', 'center', '20', 'left'): (0, 0),
        ('20', 'pick', 'ITK', 'center', '20', 'right'): (0, 0),
        ('20', 'pick', 'ITK', 'center', '40', 'right'): (29, 62),
        ('20', 'pick', 'ITK', 'center', '45', 'left'): (0, 0),
        ('20', 'pick', 'ITK', 'center', '45', 'right'): (0, 0),
        ('20', 'pick', 'ITK', 'center', '40', 'left'): (0, -5),
        ('20', 'pick', 'ITK', 'front', None, 'left'): (0, 0),
        ('20', 'pick', 'ITK', 'front', None, 'right'): (57, 61.6),
        ('20', 'pick', 'ITK', 'rear', None, 'left'): (0, 0),
        ('20', 'pick', 'ITK', 'rear', None, 'right'): (57, 54.68),
        ('20', 'pick', 'OTK', 'center', '20', 'left'): (0, 0),
        ('20', 'pick', 'OTK', 'center', '20', 'right'): (0, 0),
        ('20', 'pick', 'OTK', 'center', '40', 'left'): (0, -5),
        ('20', 'pick', 'OTK', 'center', '40', 'right'): (74, 48),
        ('20', 'pick', 'OTK', 'center', '45', 'left'): (0, 0),
        ('20', 'pick', 'OTK', 'center', '45', 'right'): (0, 0),
        ('20', 'pick', 'OTK', 'front', None, 'left'): (0, 0),
        ('20', 'pick', 'OTK', 'front', None, 'right'): (76, 43),
        ('20', 'pick', 'OTK', 'rear', None, 'left'): (0, 0),
        ('20', 'pick', 'OTK', 'rear', None, 'right'): (68, 47),
        
        ('38', 'drop', 'ITK', 'center', '20', 'left'): (0, 0),
        ('38', 'drop', 'ITK', 'center', '20', 'right'): (0, 0),
        ('38', 'drop', 'ITK', 'center', '40', 'left'): (0, 0),
        ('38', 'drop', 'ITK', 'center', '40', 'right'): (54.5, -12.8),
        ('38', 'drop', 'ITK', 'center', '45', 'left'): (0, 0),
        ('38', 'drop', 'ITK', 'center', '45', 'right'): (0, 0),
        ('38', 'drop', 'ITK', 'front', None, 'left'): (0, 0),
        ('38', 'drop', 'ITK', 'front', None, 'right'): (-45, -2.3),
        ('38', 'drop', 'ITK', 'rear', None, 'left'): (0, 0),
        ('38', 'drop', 'ITK', 'rear', None, 'right'): (31, 0),
        ('38', 'drop', 'OTK', 'center', '20', 'left'): (0, 0),
        ('38', 'drop', 'OTK', 'center', '20', 'right'): (0, 0),
        ('38', 'drop', 'OTK', 'center', '40', 'left'): (0, 0),
        ('38', 'drop', 'OTK', 'center', '40', 'right'): (0, 0),
        ('38', 'drop', 'OTK', 'center', '45', 'left'): (0, 0),
        ('38', 'drop', 'OTK', 'center', '45', 'right'): (0, 0),
        ('38', 'drop', 'OTK', 'front', None, 'left'): (0, 0),
        ('38', 'drop', 'OTK', 'front', None, 'right'): (50, 10),
        ('38', 'drop', 'OTK', 'rear', None, 'left'): (0, 0),
        ('38', 'drop', 'OTK', 'rear', None, 'right'): (0, 10),
        
        ('38', 'pick', 'ITK', 'center', '20', 'left'): (0, 0),
        ('38', 'pick', 'ITK', 'center', '20', 'right'): (0, 0),
        ('38', 'pick', 'ITK', 'center', '40', 'left'): (0, 0),
        ('38', 'pick', 'ITK', 'center', '40', 'right'): (-62, 138),
        ('38', 'pick', 'ITK', 'center', '45', 'left'): (0, 0),
        ('38', 'pick', 'ITK', 'center', '45', 'right'): (0, 0),
        ('38', 'pick', 'ITK', 'front', None, 'left'): (0, 0),
        ('38', 'pick', 'ITK', 'front', None, 'right'): (-28, 130),
        ('38', 'pick', 'ITK', 'rear', None, 'left'): (0, 0),
        ('38', 'pick', 'ITK', 'rear', None, 'right'): (4, 134),
        ('38', 'pick', 'OTK', 'center', '20', 'left'): (0, 0),
        ('38', 'pick', 'OTK', 'center', '20', 'right'): (0, 0),
        ('38', 'pick', 'OTK', 'center', '40', 'left'): (0, 0),
        ('38', 'pick', 'OTK', 'center', '40', 'right'): (-62, 124),
        ('38', 'pick', 'OTK', 'center', '45', 'left'): (0, 0),
        ('38', 'pick', 'OTK', 'center', '45', 'right'): (0, 0),
        ('38', 'pick', 'OTK', 'front', None, 'left'): (0, 0),
        ('38', 'pick', 'OTK', 'front', None, 'right'): (-28, 130),
        ('38', 'pick', 'OTK', 'rear', None, 'left'): (0, 0),
        ('38', 'pick', 'OTK', 'rear', None, 'right'): (4, 134)
    },
    CLASS_COLOR = class_colors,
    CAMERA_GUIDE_EP={
        "19": {
                "drop":(1.388889, 1.333333),
                "pick":(1.592, 1.582)
                },
        "20": {
                "drop":(1.388889, 1.333333),
                "pick":(1.592, 1.582)
                },
        "38": {
                "drop":(0.645161, 0.625),
                "pick":(0.28, 0.476190476)
                },                   
    }
)
