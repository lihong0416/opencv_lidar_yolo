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
    DEBUG=True,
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
        "19": {"40": 1100, "20": 500},
        "20": {"40": 1100, "20": 500},
        "38": {"40": 3400, "20": 1400}, 
        },
    DETECT_AREA={
        "38": [0, 0, 3840, 0, 3840, 1525, 0, 1525],
        "19": [0, 480, 2560, 592, 2560, 836, 0, 897],
        "20": [0, 554, 2560, 517, 2560, 920, 0, 832],
        },
    HAS_TRUCK_AREA={
        "38": [0, 0, 3840, 0, 3840, 1525, 0, 1525],
        "19": [0, 480, 1826, 563, 1841, 848, 0, 897],
        "20": [543, 546, 2560, 517, 2560, 920, 525, 851],
        },
    CAR_NUM_AREA = {
        "19":{'front':{'left':[],'right':[1215, 532, 1817, 556, 1840, 846, 1222, 864]},
              'rear':{'left':[],'right':[1617, 547, 2267, 572, 2288, 834, 1636, 852]},
              'center':{'left':[],'right':[1376, 539, 2029, 574, 2045, 844, 1388, 867]}},
        "20":{'front':{'left':[],'right':[1372, 532, 2379, 514, 2412, 907, 1359, 873]},
              'rear':{'left':[],'right':[2031, 521, 2560, 512, 2560, 912, 2011, 894]},
              'center':{'left':[],'right':[1011, 529, 2560, 512, 2560, 912, 1608, 885]}}
    },
    CLASS_COLOR = class_colors,
    WORK_AREA = {
        '19':{
            '20':[780, 1330],
            '40':[794, 1534],
            '45':[400, 1590],
        },
        '20':{
            '20':[1060, 1580],
            '40':[823, 1530],
            '45':[770, 1930],
        },
        '38':{
            '20':[1160,2294],
            '40':[678, 2800],
            '45':[533, 2870],
        }
    },
    # 引导参数配置
    CENTER_PARAMS={
            '19': {'guid_c': 1045, 'trolley_c':650},
            '20': {'guid_c': 1350, 'trolley_c':660},
            '38': {'guid_c': 1780, 'trolley_c': 745}
        },
    PICK_CENTER_PARAMS={
            '19': {'guid_c': 1007, 'trolley_c':715},
            '20': {'guid_c': 1365, 'trolley_c':695},
            # '38': {'guid_c': 1700, 'trolley_c': 585}
            '38': {'guid_c': 1714, 'trolley_c': 745}
        },
    OFFSET_PARAMS={
            ('19', 'drop', 'ITK', 'center', '20', 'left'): (0, 0),
            ('19', 'drop', 'ITK', 'center', '20', 'right'): (0, 0),
            ('19', 'drop', 'ITK', 'center', '40', 'left'): (0, 0),
            ('19', 'drop', 'ITK', 'center', '40', 'right'): (51.25, -43),
            ('19', 'drop', 'ITK', 'center', '45', 'left'): (0, 0),
            ('19', 'drop', 'ITK', 'center', '45', 'right'): (0, 0),
            ('19', 'drop', 'ITK', 'front', None, 'left'): (0, 0),
            ('19', 'drop', 'ITK', 'front', None, 'right'): (-18, -46),
            ('19', 'drop', 'ITK', 'rear', None, 'left'): (0, 0),
            ('19', 'drop', 'ITK', 'rear', None, 'right'): (4.5, -48),
            ('19', 'drop', 'OTK', 'center', '20', 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '20', 'right'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '40', 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '40', 'right'): (-15, 0),
            ('19', 'drop', 'OTK', 'center', '45', 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '45', 'right'): (0, 0),
            ('19', 'drop', 'OTK', 'front', None, 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'front', None, 'right'): (-15, -7),
            ('19', 'drop', 'OTK', 'rear', None, 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'rear', None, 'right'): (-15, -7),

            ('19', 'pick', 'ITK', 'center', '20', 'left'): (0, 0),
            ('19', 'pick', 'ITK', 'center', '20', 'right'): (0, 0),
            ('19', 'pick', 'ITK', 'center', '40', 'left'): (0, 0),
            ('19', 'pick', 'ITK', 'center', '40', 'right'): (-49, 47),
            ('19', 'pick', 'ITK', 'center', '45', 'left'): (0, 0),
            ('19', 'pick', 'ITK', 'center', '45', 'right'): (0, 0),
            ('19', 'pick', 'ITK', 'front', None, 'left'): (0, 0),
            ('19', 'pick', 'ITK', 'front', None, 'right'): (-81, 39),
            ('19', 'pick', 'ITK', 'rear', None, 'left'): (0, 0),
            ('19', 'pick', 'ITK', 'rear', None, 'right'): (-77, 40),
            ('19', 'pick', 'OTK', 'center', '20', 'left'): (0, 0),
            ('19', 'pick', 'OTK', 'center', '20', 'right'): (0, 0),
            ('19', 'pick', 'OTK', 'center', '40', 'left'): (0, 0),
            ('19', 'pick', 'OTK', 'center', '40', 'right'): (-47, 57),
            ('19', 'pick', 'OTK', 'center', '45', 'left'): (0, 0),
            ('19', 'pick', 'OTK', 'center', '45', 'right'): (0, 0),
            ('19', 'pick', 'OTK', 'front', None, 'left'): (0, 0),
            ('19', 'pick', 'OTK', 'front', None, 'right'): (-50, 3),
            ('19', 'pick', 'OTK', 'rear', None, 'left'): (0, 0),
            ('19', 'pick', 'OTK', 'rear', None, 'right'): (-50, 3),

            ('20', 'drop', 'ITK', 'center', '20', 'left'): (0, 0),
            ('20', 'drop', 'ITK', 'center', '20', 'right'): (0, 0),
            ('20', 'drop', 'ITK', 'center', '40', 'left'): (0, 0),
            ('20', 'drop', 'ITK', 'center', '40', 'right'): (4.25, -43),
            ('20', 'drop', 'ITK', 'center', '45', 'left'): (0, 0),
            ('20', 'drop', 'ITK', 'center', '45', 'right'): (0, 0),
            ('20', 'drop', 'ITK', 'front', None, 'left'): (0, 0),
            ('20', 'drop', 'ITK', 'front', None, 'right'): (0, -46),
            ('20', 'drop', 'ITK', 'rear', None, 'left'): (0, 0),
            ('20', 'drop', 'ITK', 'rear', None, 'right'): (21.5, -49),
            ('20', 'drop', 'OTK', 'center', '20', 'left'): (0, 0),
            ('20', 'drop', 'OTK', 'center', '20', 'right'): (0, 0),
            ('20', 'drop', 'OTK', 'center', '40', 'left'): (0, 0),
            ('20', 'drop', 'OTK', 'center', '40', 'right'): (-15, 0),
            ('20', 'drop', 'OTK', 'center', '45', 'left'): (0, 0),
            ('20', 'drop', 'OTK', 'center', '45', 'right'): (0, 0),
            ('20', 'drop', 'OTK', 'front', None, 'left'): (0, 0),
            ('20', 'drop', 'OTK', 'front', None, 'right'): (-15, 0),
            ('20', 'drop', 'OTK', 'rear', None, 'left'): (0, 0),
            ('20', 'drop', 'OTK', 'rear', None, 'right'): (0, 0),

            ('20', 'pick', 'ITK', 'center', '20', 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'center', '20', 'right'): (0, 0),
            ('20', 'pick', 'ITK', 'center', '40', 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'center', '40', 'right'): (32, 17),
            ('20', 'pick', 'ITK', 'center', '45', 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'center', '45', 'right'): (0, 0),
            ('20', 'pick', 'ITK', 'front', None, 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'front', None, 'right'): (59, 13),
            ('20', 'pick', 'ITK', 'rear', None, 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'rear', None, 'right'): (63, 14),
            ('20', 'pick', 'OTK', 'center', '20', 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'center', '20', 'right'): (0, 0),
            ('20', 'pick', 'OTK', 'center', '40', 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'center', '40', 'right'): (36, 21),
            ('20', 'pick', 'OTK', 'center', '45', 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'center', '45', 'right'): (0, 0),
            ('20', 'pick', 'OTK', 'front', None, 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'front', None, 'right'): (10, 5),
            ('20', 'pick', 'OTK', 'rear', None, 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'rear', None, 'right'): (10, 5),

            ('38', 'drop', 'ITK', 'center', '20', 'left'): (0, 0),
            ('38', 'drop', 'ITK', 'center', '20', 'right'): (0, 0),
            ('38', 'drop', 'ITK', 'center', '40', 'left'): (0, 0),
            ('38', 'drop', 'ITK', 'center', '40', 'right'): (132.75, -10),
            ('38', 'drop', 'ITK', 'center', '45', 'left'): (0, 0),
            ('38', 'drop', 'ITK', 'center', '45', 'right'): (0, 0),
            ('38', 'drop', 'ITK', 'front', None, 'left'): (0, 0),
            ('38', 'drop', 'ITK', 'front', None, 'right'): (40, -21),
            ('38', 'drop', 'ITK', 'rear', None, 'left'): (0, 0),
            ('38', 'drop', 'ITK', 'rear', None, 'right'): (94.5, -21),
            ('38', 'drop', 'OTK', 'center', '20', 'left'): (0, 0),
            ('38', 'drop', 'OTK', 'center', '20', 'right'): (0, 0),
            ('38', 'drop', 'OTK', 'center', '40', 'left'): (0, 0),
            ('38', 'drop', 'OTK', 'center', '40', 'right'): (10, -40),
            ('38', 'drop', 'OTK', 'center', '45', 'left'): (0, 0),
            ('38', 'drop', 'OTK', 'center', '45', 'right'): (0, 0),
            ('38', 'drop', 'OTK', 'front', None, 'left'): (0, 0),
            ('38', 'drop', 'OTK', 'front', None, 'right'): (10, -40),
            ('38', 'drop', 'OTK', 'rear', None, 'left'): (0, 0),
            ('38', 'drop', 'OTK', 'rear', None, 'right'): (35, -40),

            ('38', 'pick', 'ITK', 'center', '20', 'left'): (0, 0),
            ('38', 'pick', 'ITK', 'center', '20', 'right'): (0, 0),
            ('38', 'pick', 'ITK', 'center', '40', 'left'): (0, 0),
            ('38', 'pick', 'ITK', 'center', '40', 'right'): (72, 118),
            ('38', 'pick', 'ITK', 'center', '45', 'left'): (0, 0),
            ('38', 'pick', 'ITK', 'center', '45', 'right'): (0, 0),
            ('38', 'pick', 'ITK', 'front', None, 'left'): (0, 0),
            ('38', 'pick', 'ITK', 'front', None, 'right'): (70, 87),
            ('38', 'pick', 'ITK', 'rear', None, 'left'): (0, 0),
            ('38', 'pick', 'ITK', 'rear', None, 'right'): (97, 87),
            ('38', 'pick', 'OTK', 'center', '20', 'left'): (0, 0),
            ('38', 'pick', 'OTK', 'center', '20', 'right'): (0, 0),
            ('38', 'pick', 'OTK', 'center', '40', 'left'): (0, 0),
            ('38', 'pick', 'OTK', 'center', '40', 'right'): (72, 114),
            ('38', 'pick', 'OTK', 'center', '45', 'left'): (0, 0),
            ('38', 'pick', 'OTK', 'center', '45', 'right'): (0, 0),
            ('38', 'pick', 'OTK', 'front', None, 'left'): (0, 0),
            ('38', 'pick', 'OTK', 'front', None, 'right'): (62, 110),
            ('38', 'pick', 'OTK', 'rear', None, 'left'): (0, 0),
            ('38', 'pick', 'OTK', 'rear', None, 'right'): (62, 110)
        },    
        CAMERA_GUIDE_EP={
            "19": {
                    "drop":(1.369863, 1.333333),
                    "pick":(0.5, 0.67)
                   },
            "20": {
                    "drop":(1.384083, 1.351351),
                    "pick":(0.5, 0.67)
                   },
            "38": {
                    "drop":(0.650407, 0.641026),
                    "pick":(0.28, 0.64516129)
                   },                   
        }
)