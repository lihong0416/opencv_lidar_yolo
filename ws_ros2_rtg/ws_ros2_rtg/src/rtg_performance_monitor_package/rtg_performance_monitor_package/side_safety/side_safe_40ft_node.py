from algl_side_safety_package.side_safe_40ft_node import SideSafeNode
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(callbacks=["_camera_device_callback", "_lidar_callback", "_plc_callback", "_timer_check_cabin_res", "_timer_check_lock_res"])
class PrefSideSafeNode(SideSafeNode):
    pass
