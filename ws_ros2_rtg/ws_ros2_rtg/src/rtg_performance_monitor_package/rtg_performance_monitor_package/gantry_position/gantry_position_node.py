from algl_gantry_position_package.algl_gantry_position_node import GantryPositionNode
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(callbacks=["_camera_device_callback", "_rtk_callback", "_plc_callback", "_timer_callback"])
class PrefGantryPositionNode(GantryPositionNode):
    pass
