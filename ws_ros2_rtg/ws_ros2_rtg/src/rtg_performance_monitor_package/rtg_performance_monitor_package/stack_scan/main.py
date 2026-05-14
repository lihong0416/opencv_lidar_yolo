import multiprocessing
import traceback
import rclpy
from rtg_performance_monitor_package.stack_scan.stack_scan_node import PrefStackScanNode as AlglStackScanNode


def main():
    from py_common_package.data_objects.enums import SysResourcesEnum
    from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    pm = ProcessPerformanceMonitor()
    pm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory | SysResourcesEnum.gpu)

    multiprocessing.set_start_method("spawn", force=True)
    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    rclpy.init()
    logger = node.get_logger("bay_scanning_node")
    bay_scanning_node = AlglStackScanNode()

    from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

    executor = CustomMultiThreadedExecutor(num_threads=16)
    executor.add_node(bay_scanning_node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"bay_scanning_node异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        try:
            bay_scanning_node.destroy_node()
        except:
            pass
        if rclpy.ok():
            rclpy.shutdown()
        pm.stop()
