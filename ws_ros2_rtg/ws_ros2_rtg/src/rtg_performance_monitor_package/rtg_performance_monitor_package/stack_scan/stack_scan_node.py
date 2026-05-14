from algl_stack_scan_package.algl_stack_scan_node import AlglStackScanNode
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(callbacks=["_data_sync_callback", "_timer_callback"])
class PrefStackScanNode(AlglStackScanNode):
    pass
