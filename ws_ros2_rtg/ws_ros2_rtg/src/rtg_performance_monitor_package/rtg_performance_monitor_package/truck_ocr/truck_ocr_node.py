from algl_truck_ocr_package.algl_truck_ocr_mul_node import TruckOcrNode

from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(callbacks=["_camera_device_callback", "_plc_callback", "_timer_callback"])
class PrefTruckOcrNode(TruckOcrNode):
    pass
