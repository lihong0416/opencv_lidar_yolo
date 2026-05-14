import rclpy
from rtg_performance_monitor_package.gantry_position.gantry_position_node import (
    PrefGantryPositionNode as GantryPositionNode,
)
import traceback


def main():
    from py_common_package.data_objects.enums import SysResourcesEnum
    from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    pm = ProcessPerformanceMonitor()
    pm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory | SysResourcesEnum.gpu)

    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    rclpy.init()
    logger = node.get_logger("gantry_position_node")
    gantry_position_node = GantryPositionNode()

    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
        executor = CustomMultiThreadedExecutor()
        executor.add_node(gantry_position_node)
        executor.spin()
    except KeyboardInterrupt:
        logger.warning("Caught KeyboardInterrupt, shutting down gantry_position_node...")
    except ExternalShutdownException:
        logger.warning("外部请求节点关闭，gantry_position_node 正常退出")
    except Exception as e:
        logger.error(f"gantry_position_node异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        try:
            gantry_position_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()
        pm.stop()
