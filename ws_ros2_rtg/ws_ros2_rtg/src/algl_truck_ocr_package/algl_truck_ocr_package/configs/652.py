import os
from algorithms_package.configs.algl_config_base import AlglTruckOcrConfig
from ament_index_python import get_package_share_directory

config: AlglTruckOcrConfig = AlglTruckOcrConfig(
    DEBUG=False,
    LOG_SAVE_DIR=f"./node_logs/algl_truck_ocr_node/debug_data/",
    LOG_SINK=f"./node_logs/algl_truck_ocr_node/algl_truck_ocr_node.log",
    LOG_LEVEL="INFO",
    DOOR_OCR_CONFIG={
        "ocr_det_config": os.path.join(
            get_package_share_directory("algorithms_package"),
            "configs",
            "door_cntr_num_det_r50_db++_td_tr.yml",
        ),
        "ocr_rec_config": os.path.join(
            get_package_share_directory("algorithms_package"),
            "configs",
            "door_cntr_num_rec_en_PP-OCRv3.yml",
        ),
    },
    SIDE_OCR_CONFIG={
        "ocr_det_config": os.path.join(
            get_package_share_directory("algorithms_package"),
            "configs",
            "side_cntr_num_det_r50_db++_td_tr.yml",
        ),
        "ocr_rec_config": os.path.join(
            get_package_share_directory("algorithms_package"),
            "configs",
            "side_cntr_num_rec_en_PP-OCRv3.yml",
        ),
    },
    CAR_OCR_CONFIG={
        "ocr_det_config": os.path.join(
            get_package_share_directory("algorithms_package"),
            "configs",
            "car_num_det_r50_db++td_tr.yml",
        ),
        "ocr_rec_config": os.path.join(
            get_package_share_directory("algorithms_package"),
            "configs",
            "car_num_en_PP-OCRv4_rec.yml",
        ),
    },
)
