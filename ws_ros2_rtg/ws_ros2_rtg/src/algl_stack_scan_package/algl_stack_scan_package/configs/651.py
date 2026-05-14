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
            model="/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/yolo_detecter/key_points.pt",
        ),
        cameras={
            "12": StackScanCameraConfig(
                cam_height=22.53,
                trolley_offset=-1.7,
                gantry_pos=-1.75,
                row_match_threshold=30.0,
                x_center_world = 1.8,
                spread_max=1.0,
                row_position_reference=np.array([0.35, 3.58, 6.42, 9.26, 12.10, 14.94, 17.78], dtype=np.float32),
                row_center_offset=0.8,
                lane_width_m=2.0,
                offset_m=2.0,
                half_w_m=3,
                min_in=250,
                min_flank=50,
                World_Bias=-0.50,
                empty_height = 22.0,
                h_side =  0.0,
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
                [0.0, 1, 0, -0.43],
                [0.0, 0, 1, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                    ],
                dtype=np.float32,
                ),
                lidars={
                    "2": StackScanLidarConfig(
                        extrinsics=np.array(
                            [
                                [-0.00864663, -0.0174843, 0.999809, -2.97816],
                                [-0.0383521, -0.999105, -0.0178037, 1.2531],
                                [0.999226, -0.0384987, 0.00796771, -0.0405784],
                                [0., 0., 0., 1.],
                            ],
                            dtype=np.float32,
                        )
                    ),
                    "3": StackScanLidarConfig(
                        extrinsics=np.array(
                            [
                                [0.0105556, 0.999681, 0.0210227, 0.0142657],
                                [0.00601075, -0.0210654, 0.999763, 0.953005],
                                [0.999925, -0.010421, -0.00639867, 0.0560662],
                                [0., 0., 0., 1.],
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
                gantry_pos=2.52,
                row_match_threshold=30.0,
                x_center_world = -2.2,
                spread_max=1.0,
                row_position_reference=np.array([0.35, 3.58, 6.42, 9.26, 12.10, 14.94, 17.78], dtype=np.float32),
                row_center_offset=0.3,
                lane_width_m=2.0,
                offset_m=4.0,
                half_w_m=2,
                min_in=250,
                min_flank=50,
                World_Bias=-0.11,
                empty_height = 23.4,
                h_side = 0.0,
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
                [0.0, 1, 0, -0.78],
                [0.0, 0, 1, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                    ],
                dtype=np.float32,
                ),
                lidars={
                    "1": StackScanLidarConfig(
                        extrinsics=np.array([
                            [-0.000618131, -0.021036, 0.99978, 1.36324],
                            [0.00238962, -0.999776, -0.0210345, 0.371174],
                            [0.999997, 0.00237603, 0.000668259, -1.06119],
                            [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00],
                    ], dtype=np.float32)
                    ),
                    "4": StackScanLidarConfig(
                        extrinsics=np.array([
                            [0.00622796, 0.999887, - 0.0101565, 0.473344],
                            [-0.018225, 0.0102912, 0.999783, 1.14504],
                            [0.999817, -0.00604084, 0.0181203, 0.1731836],
                            [0., 0., 0., 1.],
                    ], dtype=np.float32)
                    ),
                },
                plc_id="35",
            ),
        },
    ),
)
