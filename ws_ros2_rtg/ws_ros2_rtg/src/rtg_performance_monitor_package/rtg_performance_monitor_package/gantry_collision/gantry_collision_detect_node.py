import traceback
from algl_gantry_collision_detect_package.algl_gantry_collision_detect_node import GantryCollisionDetectNode
import rclpy
from rtg_common_package.performance_monitor import CallbackPerformanceMonitor


@CallbackPerformanceMonitor(
    callbacks=["_camera_device_callback", "_lidar_callback", "_plc_callback", "_fuse_sensor_results"]
)
class PrefGantryCollisionDetectNode(GantryCollisionDetectNode):
    pass


def run_single_node(args=None, area_code=1):
    from py_common_package.data_objects.enums import SysResourcesEnum
    from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    pm = ProcessPerformanceMonitor()
    pm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory | SysResourcesEnum.gpu)

    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    import os

    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    rclpy.init(args=args)
    logger = node.get_logger("gantry_collision_detect_node")
    gantry_collision_detect_node = PrefGantryCollisionDetectNode(area_code)
    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

        executor = CustomMultiThreadedExecutor()
        executor.add_node(gantry_collision_detect_node)
        executor.spin()
    except KeyboardInterrupt:
        logger.warning("Caught KeyboardInterrupt, shutting down gantry_collision_detect_node...")
    except ExternalShutdownException:
        logger.warning("外部请求节点关闭，gantry_collision_detect_node 正常退出")
    except Exception as e:
        logger.error(f"gantry_collision_detect_node启动失败: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        try:
            gantry_collision_detect_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()

        pm.stop()
