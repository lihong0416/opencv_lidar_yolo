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
            model="/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/yolo_detecter/best.pt",
        ),
        cameras={
            "12": StackScanCameraConfig(
                cam_height=22.25,
                trolley_offset=-2.42,
                gantry_pos=-1.78,
                row_match_threshold=30.0,
                x_center_world = 1.8,
                spread_max=1.0,
                row_position_reference=np.array([0.35, 3.58, 6.42, 9.26, 12.10, 14.94, 17.78], dtype=np.float32),
                row_center_offset=0.6,
                lane_width_m=2.0,
                offset_m=4.0,
                half_w_m=2,
                min_in=120,
                min_flank=20,
                World_Bias=-0.53,
                h_side = 0.0,
                empty_height = 22.3,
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
                [0.0, 1, 0, -0.68],
                [0.0, 0, 1, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                    ],
                dtype=np.float32,
                ),
                lidars={
                    "2": StackScanLidarConfig(
                        extrinsics=np.array(
                            [
                                [0.0142204, -0.0258134, 0.999565, -3.15253],
                                [0.0158914, -0.999532, -0.0260386, 0.528068],
                                [0.999773, 0.016255, -0.0138042, -0.3276],
                                [0.0, 0.0, 0.0, 1.0]
                            ],
                            dtype=np.float32,
                        )
                    ),
                    "3": StackScanLidarConfig(
                        extrinsics=np.array(
                            [
                                [-0.000364904,      0.99976,     0.019831,    -0.108273],
                                [0.0157972,   -0.0198005,     0.999687,     0.306995],
                                [0.999867,  0.000684237,    -0.015953,     -0.256181],
                                [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
                            ],
                            dtype=np.float32,
                        )
                    ),
                },
                plc_id="35",
            ),
            "13": StackScanCameraConfig(
                cam_height=24.6,
                trolley_offset=3.90,
                gantry_pos=1.70,
                row_match_threshold=30.0,
                x_center_world = -1.7,
                spread_max=1.0,
                row_position_reference=np.array([0.35, 3.58, 6.42, 9.26, 12.10, 14.94, 17.78], dtype=np.float32),
                row_center_offset=0.2,
                lane_width_m=2.0,
                offset_m=5.0,
                half_w_m=2,
                min_in=120,
                min_flank=20,
                World_Bias=-0.32,
                h_side = 0.0,
                empty_height = 23.5,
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
                [0.0, 1, 0.0, -0.05],
                [0.0, 0.0, 1, 0],
                [0.0, 0.0, 0.0, 1.0],
                    ],
                dtype=np.float32,
                ),
                lidars={
                    "1": StackScanLidarConfig(
                        extrinsics=np.array([
                            [-0.000618131,    -0.021036,      0.99978,      1.36324],
                            [ 0.00238962,    -0.999776,   -0.0210345,    0.371174],
                            [ 0.999997,   0.00237603,  0.000668259,     -0.98119],
                            [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00],
                    ], dtype=np.float32)
                    ),
                    "4": StackScanLidarConfig(
                        extrinsics=np.array([
                            [0.0202858,    0.999702,  -0.0100266,   -0.302191],
                            [-0.00657409,   0.0101822,    0.999927,     1.08017],
                            [0.999775,  -0.0202174,  0.00661124,    0.217167],
                            [0., 0., 0., 1.],
                    ], dtype=np.float32)
                    ),
                },
                plc_id="35",
            ),
        },
    ),
)
