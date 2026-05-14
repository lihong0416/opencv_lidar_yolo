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
        "19": {"40": 1300, "20": 540},
        "20": {"40": 1300, "20": 540},
        "38": {"40": 3400, "20": 1400}, 
        },
    DETECT_AREA={
        "38": [0, 0, 3840, 0, 3840, 1525, 0, 1525],
        "19": [0, 525, 2560, 610, 2560, 860, 0, 935],
        "20": [0, 595, 2560, 530, 2560, 920, 0, 870],
        },
    HAS_TRUCK_AREA={
        "38": [0, 0, 3840, 0, 3840, 1525, 0, 1525],
        "19": [0, 368, 2560, 620, 2560, 860, 0, 935],
        "20": [0, 654, 2560, 540, 2560, 920, 0, 870],
        },
    CAR_NUM_AREA = {
        "19":{'front':{'left':[],'right':[1210, 605, 2065, 620, 2075, 865, 1195, 905]},
              'rear':{'left':[],'right':[1680, 630, 2300, 620, 2315, 845, 1700, 880]},
              'center':{'left':[],'right':[1315, 590, 2105, 595, 2110, 860, 1300, 900]}},
        "20":{'front':{'left':[],'right':[1365, 590, 2420, 575, 2430, 925, 1360, 900]},
              'rear':{'left':[],'right':[1940, 585, 2560, 560, 2560, 920, 1955, 900]},
              'center':{'left':[],'right':[1700, 570, 2560, 560, 2560, 920, 1700, 900]}}
    },
    CLASS_COLOR = class_colors,

    WORK_AREA = {
        '19':{
            '20':[816, 1348+36+10],
            '40':[540, 1545+36+10+30],
            '45':[535-36-10-13, 1613+36+10],
        },
        '20':{
            '20':[1114, 1646+36+10],
            '40':[910, 1899+36+10+30],
            '45':[930-36-10-13, 2044],
        },
        '38':{
            '20':[988, 2192+36+10],
            '40':[500, 2645+36+10+120],
            '45':[389, 2939],
        },
    },
    # 引导参数配置
    CENTER_PARAMS={
            '19': {'guid_c': 1135, 'trolley_c':725},
            '20': {'guid_c': 1385, 'trolley_c':720},
            '38': {'guid_c': 1625, 'trolley_c': 750}
        },
    PICK_CENTER_PARAMS={
            '19': {'guid_c': 1135, 'trolley_c':725},
            '20': {'guid_c': 1385, 'trolley_c':720},
            # '38': {'guid_c': 1677, 'trolley_c': 579}
            '38': {'guid_c': 1677, 'trolley_c': 750}
        },
    OFFSET_PARAMS={
            ('19', 'drop', 'ITK', 'center', '20', 'left'): (0, 0),
            ('19', 'drop', 'ITK', 'center', '20', 'right'): (0, 0),
            ('19', 'drop', 'ITK', 'center', '40', 'left'): (0, 0),
            ('19', 'drop', 'ITK', 'center', '40', 'right'): (44, 1),
            ('19', 'drop', 'ITK', 'center', '45', 'left'): (0, 0),
            ('19', 'drop', 'ITK', 'center', '45', 'right'): (0, 0),
            ('19', 'drop', 'ITK', 'front', None, 'left'): (0, 0),
            ('19', 'drop', 'ITK', 'front', None, 'right'): (-6, -3),
            ('19', 'drop', 'ITK', 'rear', None, 'left'): (0, 0),
            ('19', 'drop', 'ITK', 'rear', None, 'right'): (9.25, 3),
            ('19', 'drop', 'OTK', 'center', '20', 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '20', 'right'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '40', 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '40', 'right'): (21, 11),
            ('19', 'drop', 'OTK', 'center', '45', 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '45', 'right'): (0, 0),
            ('19', 'drop', 'OTK', 'front', None, 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'front', None, 'right'): (14, 12),
            ('19', 'drop', 'OTK', 'rear', None, 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'rear', None, 'right'): (11, 10),
            
            ('19', 'pick', 'ITK', 'center', '20', 'left'): (0, 0),
            ('19', 'pick', 'ITK', 'center', '20', 'right'): (0, 0),
            ('19', 'pick', 'ITK', 'center', '40', 'left'): (0, 0),
            ('19', 'pick', 'ITK', 'center', '40', 'right'): (-19, 20),
            ('19', 'pick', 'ITK', 'center', '45', 'left'): (0, 0),
            ('19', 'pick', 'ITK', 'center', '45', 'right'): (0, 0),
            ('19', 'pick', 'ITK', 'front', None, 'left'): (0, 0),
            ('19', 'pick', 'ITK', 'front', None, 'right'): (-30, 27),
            ('19', 'pick', 'ITK', 'rear', None, 'left'): (0, 0),
            ('19', 'pick', 'ITK', 'rear', None, 'right'): (-35, 29),
            ('19', 'pick', 'OTK', 'center', '20', 'left'): (0, 0),
            ('19', 'pick', 'OTK', 'center', '20', 'right'): (0, 0),
            ('19', 'pick', 'OTK', 'center', '40', 'left'): (0, 0),
            ('19', 'pick', 'OTK', 'center', '40', 'right'): (3, 20),
            ('19', 'pick', 'OTK', 'center', '45', 'left'): (0, 0),
            ('19', 'pick', 'OTK', 'center', '45', 'right'): (0, 0),
            ('19', 'pick', 'OTK', 'front', None, 'left'): (0, 0),
            ('19', 'pick', 'OTK', 'front', None, 'right'): (-39, 27),
            ('19', 'pick', 'OTK', 'rear', None, 'left'): (0, 0),
            ('19', 'pick', 'OTK', 'rear', None, 'right'): (-35, 29),
            
            ('20', 'drop', 'ITK', 'center', '20', 'left'): (0, 0),
            ('20', 'drop', 'ITK', 'center', '20', 'right'): (0, 0),
            ('20', 'drop', 'ITK', 'center', '40', 'left'): (0, 0),
            ('20', 'drop', 'ITK', 'center', '40', 'right'): (-28.25, 0),
            ('20', 'drop', 'ITK', 'center', '45', 'left'): (0, 0),
            ('20', 'drop', 'ITK', 'center', '45', 'right'): (0, 0),
            ('20', 'drop', 'ITK', 'front', None, 'left'): (0, 0),
            ('20', 'drop', 'ITK', 'front', None, 'right'): (-32.75, -4),
            ('20', 'drop', 'ITK', 'rear', None, 'left'): (0, 0),
            ('20', 'drop', 'ITK', 'rear', None, 'right'): (-16.5, 2),
            ('20', 'drop', 'OTK', 'center', '20', 'left'): (0, 0),
            ('20', 'drop', 'OTK', 'center', '20', 'right'): (0, 0),
            ('20', 'drop', 'OTK', 'center', '40', 'left'): (0, 0),
            ('20', 'drop', 'OTK', 'center', '40', 'right'): (-57, 8),
            ('20', 'drop', 'OTK', 'center', '45', 'left'): (0, 0),
            ('20', 'drop', 'OTK', 'center', '45', 'right'): (0, 0),
            ('20', 'drop', 'OTK', 'front', None, 'left'): (0, 0),
            ('20', 'drop', 'OTK', 'front', None, 'right'): (-42.5, 12),
            ('20', 'drop', 'OTK', 'rear', None, 'left'): (0, 0),
            ('20', 'drop', 'OTK', 'rear', None, 'right'): (-56.25, 10),
            
            ('20', 'pick', 'ITK', 'center', '20', 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'center', '20', 'right'): (0, 0),
            ('20', 'pick', 'ITK', 'center', '40', 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'center', '40', 'right'): (-12, 22),
            ('20', 'pick', 'ITK', 'center', '45', 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'center', '45', 'right'): (0, 0),
            ('20', 'pick', 'ITK', 'front', None, 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'front', None, 'right'): (13, 26),
            ('20', 'pick', 'ITK', 'rear', None, 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'rear', None, 'right'): (5, 26),
            ('20', 'pick', 'OTK', 'center', '20', 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'center', '20', 'right'): (0, 0),
            ('20', 'pick', 'OTK', 'center', '40', 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'center', '40', 'right'): (-12, 22),
            ('20', 'pick', 'OTK', 'center', '45', 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'center', '45', 'right'): (0, 0),
            ('20', 'pick', 'OTK', 'front', None, 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'front', None, 'right'): (5, 26),
            ('20', 'pick', 'OTK', 'rear', None, 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'rear', None, 'right'): (5, 26),
            
            ('38', 'drop', 'ITK', 'center', '20', 'left'): (0, 0),
            ('38', 'drop', 'ITK', 'center', '20', 'right'): (0, 0),
            ('38', 'drop', 'ITK', 'center', '40', 'left'): (0, 0),
            ('38', 'drop', 'ITK', 'center', '40', 'right'): (21.5, -8),
            ('38', 'drop', 'ITK', 'center', '45', 'left'): (0, 0),
            ('38', 'drop', 'ITK', 'center', '45', 'right'): (0, 0),
            ('38', 'drop', 'ITK', 'front', None, 'left'): (0, 0),
            ('38', 'drop', 'ITK', 'front', None, 'right'): (-69.75, 0),
            ('38', 'drop', 'ITK', 'rear', None, 'left'): (0, 0),
            ('38', 'drop', 'ITK', 'rear', None, 'right'): (-25, 0),
            ('38', 'drop', 'OTK', 'center', '20', 'left'): (0, 0),
            ('38', 'drop', 'OTK', 'center', '20', 'right'): (0, 0),
            ('38', 'drop', 'OTK', 'center', '40', 'left'): (0, 0),
            ('38', 'drop', 'OTK', 'center', '40', 'right'): (-65, -24),
            ('38', 'drop', 'OTK', 'center', '45', 'left'): (0, 0),
            ('38', 'drop', 'OTK', 'center', '45', 'right'): (0, 0),
            ('38', 'drop', 'OTK', 'front', None, 'left'): (0, 0),
            ('38', 'drop', 'OTK', 'front', None, 'right'): (-95.5, -15),
            ('38', 'drop', 'OTK', 'rear', None, 'left'): (0, 0),
            ('38', 'drop', 'OTK', 'rear', None, 'right'): (-61.25, -18),
            
            ('38', 'pick', 'ITK', 'center', '20', 'left'): (0, 0),
            ('38', 'pick', 'ITK', 'center', '20', 'right'): (0, 0),
            ('38', 'pick', 'ITK', 'center', '40', 'left'): (0, 0),
            ('38', 'pick', 'ITK', 'center', '40', 'right'): (-22, 118),
            ('38', 'pick', 'ITK', 'center', '45', 'left'): (0, 0),
            ('38', 'pick', 'ITK', 'center', '45', 'right'): (0, 0),
            ('38', 'pick', 'ITK', 'front', None, 'left'): (0, 0),
            ('38', 'pick', 'ITK', 'front', None, 'right'): (-63, 104),
            ('38', 'pick', 'ITK', 'rear', None, 'left'): (0, 0),
            ('38', 'pick', 'ITK', 'rear', None, 'right'): (-28, 100),
            ('38', 'pick', 'OTK', 'center', '20', 'left'): (0, 0),
            ('38', 'pick', 'OTK', 'center', '20', 'right'): (0, 0),
            ('38', 'pick', 'OTK', 'center', '40', 'left'): (0, 0),
            ('38', 'pick', 'OTK', 'center', '40', 'right'): (-22, 118),
            ('38', 'pick', 'OTK', 'center', '45', 'left'): (0, 0),
            ('38', 'pick', 'OTK', 'center', '45', 'right'): (0, 0),
            ('38', 'pick', 'OTK', 'front', None, 'left'): (0, 0),
            ('38', 'pick', 'OTK', 'front', None, 'right'): (-63, 104),
            ('38', 'pick', 'OTK', 'rear', None, 'left'): (0, 0),
            ('38', 'pick', 'OTK', 'rear', None, 'right'): (-28, 100)
        }, 
        CAMERA_GUIDE_EP={
            "19": {
                    "drop":(0.625, 0.64),
                    "pick":(0.625, 0.64)
                   },
            "20": {
                    "drop":(0.625, 0.63),
                    "pick":(0.625, 0.63)
                   },
            "38": {
                    "drop":(0.377358491, 0.476190476),
                    "pick":(0.28, 0.476190476)
                   },                   
        }
)
