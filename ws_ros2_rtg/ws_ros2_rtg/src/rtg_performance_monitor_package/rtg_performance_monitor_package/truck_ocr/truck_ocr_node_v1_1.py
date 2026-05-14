
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor

from algl_truck_ocr_package.node.algl_truck_ocr_node import TruckOCRNode


@CallbackPerformanceMonitor(callbacks=["_camera_device_callback", "_plc_callback", "_timer_callback"])
class PrefTruckOcrNode(TruckOCRNode):
    pass
