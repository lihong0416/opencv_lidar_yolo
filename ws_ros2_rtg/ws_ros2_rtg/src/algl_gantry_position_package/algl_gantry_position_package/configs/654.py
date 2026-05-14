import os
import numpy as np

from algorithms_package.configs.algl_config_base import AlglGantryPositionConfig
from ament_index_python import get_package_share_directory

# 大车视觉定位配置参数
HOMOGRAPHY_MATRIX_C22 = np.array([[8.06620202e-03, -4.70940576e-05, -1.38915119e+01],
                                  [-9.29697369e-05, -8.10761533e-03, 8.66999472e+00],
                                  [1.20402468e-05, 2.27568616e-04, 1.00000000e+00]], dtype=np.float32)
CENTER_X_C22 = 1780
OFFSET_C22 = 0.3993
Y_COOR_LIMIT = [500, 750]
BAYNUM_LIST_Y1 = ["02","04","05","06","07","08","09","10","12","14","15","16","17","18","19","20","22",
                   "24","25","26","27","29","30"]
BAYNUM_LIST_Y2 = ["32","34","35","36","37","38","39","40","41","42","44","46","47","48","49","50","51","52","54","55","56"]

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
        "baynum_rec.yml",
    ),
    LAND_MODEL_P=os.path.join(
        get_package_share_directory("algorithms_package"), 
        "weights", 
        "lane0908.pth"
    ),
    # C22相机视觉定位配置
    HOMOGRAPHY_MATRIX_C22=HOMOGRAPHY_MATRIX_C22,
    CENTER_X_C22=CENTER_X_C22,
    OFFSET_C22=OFFSET_C22,
    Y_COOR_LIMIT=Y_COOR_LIMIT,
    BAYNUM_LIST_Y1=BAYNUM_LIST_Y1,
    BAYNUM_LIST_Y2=BAYNUM_LIST_Y2,
    # RMC信息计算参数
    RMC_KAPPA1 = 1.127374652487,
    RMC_KAPPA2 = -0.293389586827,
    RMC_BIAS = 495234.4439,
    CAMERA_CROP_ROI={
        "38": {
            "BOTTOM_MID_POINT": [1765,1725],
            "ROI_REGION": [1515, 875 , 2015, 1375]
        }
    },
    BIAS_COEF_X=0.611688,
    BIAS_COEF_Y=0.109091,
    BIAS_CONSTANT=99.672727,
)
