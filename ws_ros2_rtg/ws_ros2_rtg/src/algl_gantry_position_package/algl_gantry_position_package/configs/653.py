import os
import numpy as np

from algorithms_package.configs.algl_config_base import AlglGantryPositionConfig
from ament_index_python import get_package_share_directory

config: AlglGantryPositionConfig = AlglGantryPositionConfig(
    DEBUG=False,
    LOG_SAVE_DIR=f"./node_logs/algl_gantry_position_node/debug_data/",
    LOG_SINK=f"./node_logs/algl_gantry_position_node/algl_gantry_position_node.log",
    LOG_LEVEL="INFO",
    AGSS_DISTANCE=8.4, # 单位m
    MAP_PATH=os.path.join(
        get_package_share_directory("algl_gantry_position_package"), 
        "Y1Y2.json"
    ),
    LAND_SEG_ROI={
        "29": [940, 1440, 730, 1900],
        "30": [940, 1440, 600, 1800],
        "31": [940, 1440, 730, 1800],
        "32": [940, 1440, 900, 1870],
    },
    OCR_CONFIG=os.path.join(
        get_package_share_directory("algorithms_package"),
        "configs",
        "baynum_en_PP-OCRv4_rec.yml",
    ),
    LAND_MODEL_P=os.path.join(
        get_package_share_directory("algorithms_package"), 
        "weights", 
        # "lane_seg.pth"
        "lane0908.pth"
    ),
    # RMC信息计算参数
    RMC_KAPPA1=0.96973565,
    RMC_KAPPA2=0.24415725,
    RMC_BIAS=-801456.4763,
    CAMERA_CROP_ROI={
        "38": {
            "BOTTOM_MID_POINT": [1765,1725],
            "ROI_REGION": [1515, 875 , 2015, 1375]
        }
    },
    # Bias计算系数配置
    BIAS_COEF_X=0.571429,
    BIAS_COEF_Y=0,
    BIAS_CONSTANT=9.092857,
)