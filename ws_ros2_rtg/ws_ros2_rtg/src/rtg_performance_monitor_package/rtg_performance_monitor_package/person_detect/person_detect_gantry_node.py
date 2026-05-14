from algl_person_detect_package.node.algl_person_detect_gantry_node import PersonDetectGantryNode
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(callbacks=["_camera_device_callback", "_timer_callback"])
class PrefPersonDetectGantryNode(PersonDetectGantryNode):
    pass
