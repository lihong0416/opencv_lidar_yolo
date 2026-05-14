from algl_truck_detect_package.algl_truck_detect_mul_node_v1_1 import TruckDetectNode

from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(callbacks=["_camera_device_callback", "_plc_callback", "_timer_callback"])
class PrefTruckDetectNode(TruckDetectNode):
    pass