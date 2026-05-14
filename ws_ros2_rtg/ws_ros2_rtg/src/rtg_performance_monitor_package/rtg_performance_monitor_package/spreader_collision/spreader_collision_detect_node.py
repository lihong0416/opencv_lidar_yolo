from algl_spreader_collision_detect_package.algl_spreader_collision_detect_node import SpreaderCollisionDetectNode
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(callbacks=[ "_lidar_callback", "_laser_callback", "_timer_callback"])
class PrefSpreaderCollisionDetectNode(SpreaderCollisionDetectNode):
    pass
