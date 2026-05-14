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
                cam_height=22.42,
                trolley_offset=-1.7,
                gantry_pos=-1.90,
                row_match_threshold=30.0,
                x_center_world = 1.7,
                spread_max=1.0,
                row_position_reference=np.array([0.35, 3.58, 6.42, 9.26, 12.10, 14.94, 17.78], dtype=np.float32),
                row_center_offset=0.6,
                lane_width_m=2.0,
                offset_m=4.0,
                half_w_m=2,
                min_in=120,
                min_flank=20,
                World_Bias=-0.36,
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
                [0.0, 1, 0, 0.6],
                [0.0, 0, 1, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                    ],
                dtype=np.float32,
                ),
                lidars={
                    "2": StackScanLidarConfig(
                        extrinsics=np.array(
                            [
                                [-0.00377773,   0.0142555,    0.999891,    -3.68059],
                                [-0.00772246,   -0.999867,    0.014226,     1.37757],
                                [0.999963, -0.00766755,  0.00388672,    -0.06816],
                                [0., 0., 0., 1.],
                            ],
                            dtype=np.float32,
                        )
                    ),
                    "3": StackScanLidarConfig(
                        extrinsics=np.array(
                            [
                                [0.00830132, 0.999679, -0.022037, -0.784576],
                                [-0.0224851, 0.0222419, 0.999514, 1.45082],
                                [0.999705, -0.00780126, 0.0224977, -0.0656984],
                                [0., 0., 0., 1.]
                            ],
                            dtype=np.float32,
                        )
                    ),
                },
                plc_id="35",
            ),
            "13": StackScanCameraConfig(
                cam_height=24.63,
                trolley_offset=3.90,
                gantry_pos=1.94,
                row_match_threshold=30.0,
                x_center_world = -2.0,
                spread_max=1.0,
                row_position_reference=np.array([0.35, 3.58, 6.42, 9.26, 12.10, 14.94, 17.78], dtype=np.float32),
                row_center_offset=0.2,
                lane_width_m=2.0,
                offset_m=5.0,
                half_w_m=2,
                min_in=120,
                min_flank=20,
                World_Bias=-0.39,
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
                [0.0, 1, 0.0, -0.59],
                [0.0, 0.0, 1, 0],
                [0.0, 0.0, 0.0, 1.0],
                    ],
                dtype=np.float32,
                ),
                lidars={
                    "1": StackScanLidarConfig(
                        extrinsics=np.array([
                            [-0.00636555,   0.0155111,     0.99986,     1.78941],
                            [0.0115686,   -0.999811,    0.015584,     0.19864],
                            [0.999913,   0.0116661,  0.00618492,   -0.942101],
                            [0., 0., 0., 1.],
                    ], dtype=np.float32)
                    ),
                    "4": StackScanLidarConfig(
                        extrinsics=np.array([
                            [0.0153119,     0.99979, - 0.0100297, - 0.0629354],
                            [0.00728937,  0.00994019,    0.999922,    0.946155],
                            [0.999859, -0.0153833, -0.00730351,    0.248514],
                            [ 0., 0., 0., 1. ],
                    ], dtype=np.float32)
                    ),
                },
                plc_id="35",
            ),
        },
    ),
)
