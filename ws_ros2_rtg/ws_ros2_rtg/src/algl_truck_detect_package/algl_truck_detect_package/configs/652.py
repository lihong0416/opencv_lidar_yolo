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
        "19": {"40": 1100, "20": 500},
        "20": {"40": 1100, "20": 500},
        "38": {"40": 3400, "20": 1400}, 
        },
    DETECT_AREA={
        "38": [0, 0, 3840, 0, 3840, 1525, 0, 1525],
        "19": [660, 600, 1427, 555, 2280, 560, 2280, 845, 1460, 876, 680, 867],
        "20": [300, 585, 1990, 585, 1990, 910, 300, 910],
        },
    HAS_TRUCK_AREA={
        "38": [0, 0, 3840, 0, 3840, 1525, 0, 1525],
        "19": [660, 580, 2300, 580, 2300, 820, 660, 820],
        "20": [150, 600, 1970, 600, 1970, 820, 150, 820],
        },
    CAR_NUM_AREA = {
        "19":{'front':{'left':[],'right':[1735, 580, 2050, 580, 2050, 820, 1735, 820]},
              'rear':{'left':[],'right':[2150, 580, 2500, 580, 2500, 820, 2150, 820]},
              'center':{'left':[],'right':[1500, 580, 2300, 580, 2300, 820, 1500, 820]}},
        "20":{'front':{'left':[],'right':[1300, 600, 1635, 600, 1635, 820, 1300, 820]},
              'rear':{'left':[],'right':[1900, 600, 2200, 600, 2200, 820, 1900, 820]},
              'center':{'left':[],'right':[1150, 600, 1950, 600, 1950, 820, 1150, 820]}}
    },
    CLASS_COLOR = class_colors,
    WORK_AREA = {
        '19':{
            '20':[1220,1725],
            '40':[1025,1940],
            '45':[965,1990],
        },
        '20':{
            '20':[810,1310],
            '40':[620,1540],
            '45':[560,1590],
        },
        '38':{
            '20':[1106,2320],
            '40':[635, 2850],
            '45':[530, 2970],
        }
    },
    # 引导参数配置
    CENTER_PARAMS={
            '19': {'guid_c': 1480, 'trolley_c':710},
            '20': {'guid_c': 1090, 'trolley_c':750},
            '38': {'guid_c': 1725, 'trolley_c': 775}
        },
    OFFSET_PARAMS={
            ('19', 'drop', 'ITK', 'center', '20', 'left'): (-15, 0),
            ('19', 'drop', 'ITK', 'center', '20', 'right'): (-15, 0),
            ('19', 'drop', 'ITK', 'center', '40', 'left'): (-15, 0),
            ('19', 'drop', 'ITK', 'center', '40', 'right'): (13.25, 4),
            ('19', 'drop', 'ITK', 'center', '45', 'left'): (-15, 0),
            ('19', 'drop', 'ITK', 'center', '45', 'right'): (-15, 0),
            ('19', 'drop', 'ITK', 'front', None, 'left'): (-15, 0),
            ('19', 'drop', 'ITK', 'front', None, 'right'): (-21.25, 2),
            ('19', 'drop', 'ITK', 'rear', None, 'left'): (-15, 0),
            ('19', 'drop', 'ITK', 'rear', None, 'right'): (-7.25, 2),
            ('19', 'drop', 'OTK', 'center', '20', 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '20', 'right'): (-15, 0),
            ('19', 'drop', 'OTK', 'center', '40', 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '40', 'right'): (13, 4),
            ('19', 'drop', 'OTK', 'center', '45', 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'center', '45', 'right'): (13, 0),
            ('19', 'drop', 'OTK', 'front', None, 'left'): (-15, 0),
            ('19', 'drop', 'OTK', 'front', None, 'right'): (0, 2),
            ('19', 'drop', 'OTK', 'rear', None, 'left'): (0, 0),
            ('19', 'drop', 'OTK', 'rear', None, 'right'): (0, 2),
            
            ('19', 'pick', 'ITK', 'center', '20', 'left'): (-40, 0),
            ('19', 'pick', 'ITK', 'center', '20', 'right'): (-40, 0),
            ('19', 'pick', 'ITK', 'center', '40', 'left'): (-40, 43),
            ('19', 'pick', 'ITK', 'center', '40', 'right'): (-43, 16),
            ('19', 'pick', 'ITK', 'center', '45', 'left'): (-40, 0),
            ('19', 'pick', 'ITK', 'center', '45', 'right'): (-40, 0),
            ('19', 'pick', 'ITK', 'front', None, 'left'): (-40, 0),
            ('19', 'pick', 'ITK', 'front', None, 'right'): (-44, 9),
            ('19', 'pick', 'ITK', 'rear', None, 'left'): (-40, 0),
            ('19', 'pick', 'ITK', 'rear', None, 'right'): (-46, 7),
            ('19', 'pick', 'OTK', 'center', '20', 'left'): (-40, 0),
            ('19', 'pick', 'OTK', 'center', '20', 'right'): (-40, 0),
            ('19', 'pick', 'OTK', 'center', '40', 'left'): (-35, 35),
            ('19', 'pick', 'OTK', 'center', '40', 'right'): (-45, 16),
            ('19', 'pick', 'OTK', 'center', '45', 'left'): (-40, 0),
            ('19', 'pick', 'OTK', 'center', '45', 'right'): (-40, 16),
            ('19', 'pick', 'OTK', 'front', None, 'left'): (-40, 0),
            ('19', 'pick', 'OTK', 'front', None, 'right'): (-40, 16),
            ('19', 'pick', 'OTK', 'rear', None, 'left'): (-40, 0),
            ('19', 'pick', 'OTK', 'rear', None, 'right'): (-40, 16),
            
            ('20', 'drop', 'ITK', 'center', '20', 'left'): (0, 45),
            ('20', 'drop', 'ITK', 'center', '20', 'right'): (0, 45),
            ('20', 'drop', 'ITK', 'center', '40', 'left'): (0, 45),
            ('20', 'drop', 'ITK', 'center', '40', 'right'): (37.25, 45),
            ('20', 'drop', 'ITK', 'center', '45', 'left'): (0, 45),
            ('20', 'drop', 'ITK', 'center', '45', 'right'): (0, 45),
            ('20', 'drop', 'ITK', 'front', None, 'left'): (0, 45),
            ('20', 'drop', 'ITK', 'front', None, 'right'): (0.75, 37),
            ('20', 'drop', 'ITK', 'rear', None, 'left'): (0, 35),
            ('20', 'drop', 'ITK', 'rear', None, 'right'): (19.75, 35),
            ('20', 'drop', 'OTK', 'center', '20', 'left'): (0, 45),
            ('20', 'drop', 'OTK', 'center', '20', 'right'): (0, 45),
            ('20', 'drop', 'OTK', 'center', '40', 'left'): (0, 45),
            ('20', 'drop', 'OTK', 'center', '40', 'right'): (10, 45),
            ('20', 'drop', 'OTK', 'center', '45', 'left'): (0, 45),
            ('20', 'drop', 'OTK', 'center', '45', 'right'): (0, 45),
            ('20', 'drop', 'OTK', 'front', None, 'left'): (0, 45),
            ('20', 'drop', 'OTK', 'front', None, 'right'): (0, 45),
            ('20', 'drop', 'OTK', 'rear', None, 'left'): (0, 45),
            ('20', 'drop', 'OTK', 'rear', None, 'right'): (0, 45),
            
            ('20', 'pick', 'ITK', 'center', '20', 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'center', '20', 'right'): (0, 42),
            ('20', 'pick', 'ITK', 'center', '40', 'left'): (0, -5),
            ('20', 'pick', 'ITK', 'center', '40', 'right'): (50, 50),
            ('20', 'pick', 'ITK', 'center', '45', 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'center', '45', 'right'): (0, 0),
            ('20', 'pick', 'ITK', 'front', None, 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'front', None, 'right'): (33, 42),
            ('20', 'pick', 'ITK', 'rear', None, 'left'): (0, 0),
            ('20', 'pick', 'ITK', 'rear', None, 'right'): (38, 40),
            ('20', 'pick', 'OTK', 'center', '20', 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'center', '20', 'right'): (37, 30),
            ('20', 'pick', 'OTK', 'center', '40', 'left'): (0, -0),
            ('20', 'pick', 'OTK', 'center', '40', 'right'): (57, 42),
            ('20', 'pick', 'OTK', 'center', '45', 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'center', '45', 'right'): (0, 42),
            ('20', 'pick', 'OTK', 'front', None, 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'front', None, 'right'): (42, 42),
            ('20', 'pick', 'OTK', 'rear', None, 'left'): (0, 0),
            ('20', 'pick', 'OTK', 'rear', None, 'right'): (38, 42),
            
            ('38', 'drop', 'ITK', 'center', '20', 'left'): (0, 20),
            ('38', 'drop', 'ITK', 'center', '20', 'right'): (0, 20),
            ('38', 'drop', 'ITK', 'center', '40', 'left'): (0, 40),
            ('38', 'drop', 'ITK', 'center', '40', 'right'): (59.5, 40),
            ('38', 'drop', 'ITK', 'center', '45', 'left'): (59.5, 20),
            ('38', 'drop', 'ITK', 'center', '45', 'right'): (0, 20),
            ('38', 'drop', 'ITK', 'front', None, 'left'): (-13, 20),
            ('38', 'drop', 'ITK', 'front', None, 'right'): (-13, 20),
            ('38', 'drop', 'ITK', 'rear', None, 'left'): (27, 20),
            ('38', 'drop', 'ITK', 'rear', None, 'right'): (19, 20),
            ('38', 'drop', 'OTK', 'center', '20', 'left'): (-210, 20),
            ('38', 'drop', 'OTK', 'center', '20', 'right'): (-210, 20),
            ('38', 'drop', 'OTK', 'center', '40', 'left'): (-30, 20),
            ('38', 'drop', 'OTK', 'center', '40', 'right'): (-30, 20),
            ('38', 'drop', 'OTK', 'center', '45', 'left'): (0, 20),
            ('38', 'drop', 'OTK', 'center', '45', 'right'): (-19, 20),
            ('38', 'drop', 'OTK', 'front', None, 'left'): (0, 20),
            ('38', 'drop', 'OTK', 'front', None, 'right'): (-63, 20),
            ('38', 'drop', 'OTK', 'rear', None, 'left'): (30, 20),
            ('38', 'drop', 'OTK', 'rear', None, 'right'): (-19, 20),
            
            ('38', 'pick', 'ITK', 'center', '20', 'left'): (0, 110),
            ('38', 'pick', 'ITK', 'center', '20', 'right'): (0, 120),
            ('38', 'pick', 'ITK', 'center', '40', 'left'): (0, 110),
            ('38', 'pick', 'ITK', 'center', '40', 'right'): (-48, 146),
            ('38', 'pick', 'ITK', 'center', '45', 'left'): (0, 110),
            ('38', 'pick', 'ITK', 'center', '45', 'right'): (0, 110),
            ('38', 'pick', 'ITK', 'front', None, 'left'): (0, 110),
            ('38', 'pick', 'ITK', 'front', None, 'right'): (-35, 120),
            ('38', 'pick', 'ITK', 'rear', None, 'left'): (0, 110),
            ('38', 'pick', 'ITK', 'rear', None, 'right'): (-33, 120),
            ('38', 'pick', 'OTK', 'center', '20', 'left'): (0, 110),
            ('38', 'pick', 'OTK', 'center', '20', 'right'): (0, 110),
            ('38', 'pick', 'OTK', 'center', '40', 'left'): (0, 110),
            ('38', 'pick', 'OTK', 'center', '40', 'right'): (-15, 140),
            ('38', 'pick', 'OTK', 'center', '45', 'left'): (0, 110),
            ('38', 'pick', 'OTK', 'center', '45', 'right'): (0, 110),
            ('38', 'pick', 'OTK', 'front', None, 'left'): (0, 110),
            ('38', 'pick', 'OTK', 'front', None, 'right'): (-19, 110),
            ('38', 'pick', 'OTK', 'rear', None, 'left'): (0, 110),
            ('38', 'pick', 'OTK', 'rear', None, 'right'): (-33, 110)
        },  
        CAMERA_GUIDE_EP={
            "19": {
                    "drop":(1.403509, 1.333333),
                    "pick":(1.592, 1.582)
                   },
            "20": {
                    "drop":(1.388889, 1.333333),
                    "pick":(1.592, 1.582)
                   },
            "38": {
                    "drop":(0.650407, 0.636943),
                    "pick":(0.28, 0.476190476)
                   },                   
        }      
)
