from py_common_package.dynamic_thread_pool import CustomDynamicThreadPool
from rclpy.executors import MultiThreadedExecutor

class CustomMultiThreadedExecutor(MultiThreadedExecutor):
    def __init__(self, num_threads=16, queue_size=64, idle_timeout=0.5):
        super().__init__(num_threads=num_threads)
        self._executor = CustomDynamicThreadPool(max_threads=num_threads, max_queue=queue_size,idle_timeout=idle_timeout)