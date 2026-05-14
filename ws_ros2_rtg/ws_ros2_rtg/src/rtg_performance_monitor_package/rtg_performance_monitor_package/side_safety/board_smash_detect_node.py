from algl_side_safety_package.board_smash_detect_node import BoardSmashDetNode
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(
    callbacks=[
        "_camera_device_callback",
        "_plc_callback",
        "_imu_callback",
        "_timer_imu_sample",
        "_timer_imu_check",
        "_timer_pos_check",
        "_get_cam_res",
    ]
)
class PrefBoardSmashDetectNode(BoardSmashDetNode):
    pass
