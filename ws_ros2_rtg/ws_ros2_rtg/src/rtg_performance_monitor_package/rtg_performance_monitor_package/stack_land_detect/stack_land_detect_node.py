from algl_stack_land_detect_package.algl_stack_land_deteck_3model import StackLandDetectNode
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(callbacks=["_camera_device_callback", "_plc_callback", "_lidar_callback", "_laser_callback", "_timer_callback"])
class PrefStackLandDetectNode(StackLandDetectNode):
    pass
