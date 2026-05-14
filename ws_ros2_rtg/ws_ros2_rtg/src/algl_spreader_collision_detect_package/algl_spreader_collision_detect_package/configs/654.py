from algorithms_package.configs.algl_config_base import AlglSpreaderCollisionDetectConfig
import numpy as np


config = AlglSpreaderCollisionDetectConfig(
    DEBUG = False,
    LOG_SAVE_DIR= f'./debug_img_save',
    LOG_SINK= f"./node_logs/algl_spreader_collision_detect_node/algl_spreader_collision_detect_node.log",
    LOG_LEVEL="INFO",
    
    ROI_RANGE = [0, -2, 3, 3],
    LIDAR_CONFIG = {
        40: ((0.05, 2.96 + 0.3), -91.7 * np.pi / 180, False),
        41: ((0.05, 3.22 + 0.3), -90 * np.pi / 180, True),
        42: ((0.05, 3.22 + 0.3), -91.5 * np.pi / 180, False),
        43: ((0.0, 2.94 + 0.3), -91.2 * np.pi / 180, False),
        44: ((0.03, 3.22 + 0.3), -90.5 * np.pi / 180, True),
        45: ((0.02, 3.22 + 0.3), -90.6 * np.pi / 180, False),
    },
    MIN_X_SPAN=0.5,
    CONTAINER_HEIGHT_ROI_X=(0, 4),
    CONTAINER_HEIGHT_ROI_Y=(-0.5, 0.5),
    CONTAINER_HEIGHT_THRESHOLD=3.2
)