from algl_person_detect_package.node.algl_person_detect_spreader_node import PersonDetectSpreaderNode
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(callbacks=["_camera_device_callback", "_plc_callback", "_timer_callback"])
class PrefPersonDetectSpreaderNode(PersonDetectSpreaderNode):
    pass
