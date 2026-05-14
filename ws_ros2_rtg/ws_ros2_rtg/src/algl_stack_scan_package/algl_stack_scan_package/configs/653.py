import numpy as np
import os

from algorithms_package.configs.algl_config_base import (
    AlglStackScanConfig,
    StackScanSensorConfig,
)

from algorithms_package.configs.algl_config_base import (
    StackScanCameraConfig,
    StackScanLidarConfig,
    StackScanModelDefault,
)
from ament_index_python import get_package_share_directory

models_dir = os.path.join(get_package_share_directory("algl_stack_scan_package"), "models")

config: AlglStackScanConfig = AlglStackScanConfig(
    DEBUG=False,
    LOG_SAVE_DIR=f"./node_logs/algl_stack_scan_node/debug_data/",
    LOG_SINK=f"./node_logs/algl_stack_scan_node/algl_stack_scan_node.log",
    LOG_LEVEL="INFO",
    offset_from_bay_center_threshold=1.0,
    sensor_configs=StackScanSensorConfig(
        model_defaults=StackScanModelDefault(
            image_W=3840,
            image_H=2160,
            imgsz=1024,
            conf=0.25,
            kpt_conf=0.5,
            model="/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/yolo_detecter/key_points_260318.pt",
        ),
        cameras={
            "12": StackScanCameraConfig(
                cam_height=22.5,
                trolley_offset=-1.7,
                gantry_pos=-1.80,
                row_match_threshold=30.0,
                x_center_world = 1.5,
                spread_max=1.0,
                row_position_reference=np.array([0.35, 3.58, 6.42, 9.26, 12.10, 14.94, 17.78], dtype=np.float32),
                row_center_offset=0.8,
                lane_width_m=2.0,
                offset_m=2.0,
                half_w_m=3,
                min_in=120,
                min_flank=50,
                World_Bias=-0.89,
                empty_height = 22.0,
                h_side =  0.11,
                K=np.array(
                    [
                        [2.37430926e+03, 0.00000000e+00, 1.89364382e+03],
                        [0.00000000e+00, 2.37617164e+03, 1.04126207e+03],
                        [0.00000000e+00, 0.00000000e+00, 1.00000000e+00],
                    ],
                    dtype=np.float32,
                ),
                D=np.array([-4.41075573e-01,  2.66175603e-01,  4.11806547e-05, -6.62017879e-05, -1.00636169e-01], dtype=np.float32),
                T=np.array(
                    [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1, 0, -0.05],
                [0.0, 0, 1, 0.11],
                [0.0, 0.0, 0.0, 1.0],
                    ],
                dtype=np.float32,
                ),
                lidars={
                    "2": StackScanLidarConfig(
                        extrinsics=np.array(
                            [
                                [-0.0267418,  -0.0066843,    0.999619,    -2.92937],
                                [-0.0272068,   -0.999601, -0.00741201,   0.734021],
                                [0.999272,  -0.0273945,   0.0265487,   -0.185607],
                                [0., 0., 0., 1.],
                            ],
                            dtype=np.float32,
                        )
                    ),
                    "3": StackScanLidarConfig(
                        extrinsics=np.array(
                            [
                                [0.0232692,    0.999677,  0.00424199,  -0.0241761],
                                [0.0184322, -0.00465128,    0.999827,    0.557806],
                                [0.999552,  -0.0231828,  -0.0187021,   -0.108362],
                                [0., 0., 0., 1.],
                            ],
                            dtype=np.float32,
                        )
                    ),
                },
                plc_id="35",
            ),
            "13": StackScanCameraConfig(
                cam_height=23.85,
                trolley_offset=3.90,
                gantry_pos=2.20,
                row_match_threshold=30.0,
                x_center_world = -2.0,
                spread_max=1.0,
                row_position_reference=np.array([0.35, 3.58, 6.42, 9.26, 12.10, 14.94, 17.78], dtype=np.float32),
                row_center_offset=0.2,
                lane_width_m=2.0,
                offset_m=4.0,
                half_w_m=2,
                min_in=120,
                min_flank=50,
                World_Bias=-0.2,
                empty_height = 23.4,
                h_side = 0.1,
                K=np.array(
                    [
                        [2.37430926e03, 0.00000000e00, 1.89364382e03],
                        [0.00000000e00, 2.37617164e03, 1.04126207e03],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                ),
                D=np.array(
                    [-4.41075573e-01, 2.66175603e-01, 4.11806547e-05, -6.62017879e-05, -1.00636169e-01],
                    dtype=np.float32,
                ),
                T=np.array(
                    [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1, 0, -0.85],
                [0.0, 0, 1, 0.1],
                [0.0, 0.0, 0.0, 1.0],
                    ],
                dtype=np.float32,
                ),
                lidars={
                    "1": StackScanLidarConfig(
                        extrinsics=np.array([
                            [ 0.00734957,  0.015576 ,  0.999852 ,  1.87522 ],
                            [ 0.00811587, -0.999847 ,  0.0155163,  0.304709],
                            [ 0.99994   ,  0.00800062, -0.00747484, -1.88084],
                            [ 0., 0., 0., 1. ],
                    ], dtype=np.float32)
                    ),
                    "4": StackScanLidarConfig(
                        extrinsics=np.array([
                            [-0.00203777,  0.99999109,  0.01127575,  0.14578709],
                            [-0.00526872, -0.01087276,  1.00004239,  1.21063062],
                            [ 1.00001763,  0.00171005,  0.00352543, -0.6076363],
                            [ 0.        ,  0.        ,  0.        ,  1.        ],
                    ], dtype=np.float32)
                    ),
                },
                plc_id="35",
            ),
        },
    ),
)
