from rclpy import node
from rclpy.impl.rcutils_logger import RcutilsLogger
# from rtg_common_package.loggers.db_logger import Api_msg_recorder, Db_handler
from py_common_package.data_objects.enums import SysResourcesEnum
from py_common_package.system.performance_monitor import ProcessPerformanceMonitor
from .ros2.api_node_manager import ApiNodeManager


def main(args=None):
    # logger: RcutilsLogger = node.get_logger("main_performance_monitor")

    # ppm = ProcessPerformanceMonitor(logger=logger)
    # ppm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory)

    api_node_manager: ApiNodeManager = ApiNodeManager()

    try:
        api_node_manager.run_all(args)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    # finally:
        # ppm.stop()
        # Db_handler.close()
        # Api_msg_recorder.close()


if __name__ == "__main__":
    main()
