from algl_side_safety_package.algl_side_safety_node import SideSafetyNode
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(callbacks=["_camera_device_callback", "_plc_callback", "_timer_callback"])
class PrefSideSafetyNode(SideSafetyNode):
    pass
