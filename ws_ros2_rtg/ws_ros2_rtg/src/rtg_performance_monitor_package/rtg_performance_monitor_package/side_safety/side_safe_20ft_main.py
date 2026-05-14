import traceback

from algl_side_safety_package.workers.process_cabin_smash import SideTruckCabinSmashProcess
from algl_side_safety_package.workers.process_side_safe import SideSafeProcess
from .side_safe_20ft_node import PrefSideSafeNode as SideSafeNode
import rclpy


def main(args=None):
    from py_common_package.data_objects.enums import SysResourcesEnum
    from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    pm = ProcessPerformanceMonitor()
    pm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory | SysResourcesEnum.gpu)

    import multiprocessing

    multiprocessing.set_start_method("spawn")

    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    rclpy.init(args=args)
    logger = node.get_logger("SideSafeNode")

    cabin_det_queue = multiprocessing.Queue(maxsize=4)
    cabin_res_queue = multiprocessing.Queue(maxsize=4)

    camlidar_det_queue = multiprocessing.Queue(maxsize=4)
    lock_res_queue = multiprocessing.Queue(maxsize=4)

    cabin_det_worker = SideTruckCabinSmashProcess(
        input_queue=cabin_det_queue,
        output_queue=cabin_res_queue,
    )
    cabin_det_worker.start()

    side_safe_woker = SideSafeProcess(input_queue=camlidar_det_queue, lock_res_queue=lock_res_queue)
    side_safe_woker.start()

    side_20ft_detect_node = SideSafeNode(
        cabin_det_queue=cabin_det_queue,
        cabin_res_queue=cabin_res_queue,
        camlidar_det_queue=camlidar_det_queue,
        lock_res_queue=lock_res_queue,
    )

    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

        executor = CustomMultiThreadedExecutor()
        executor.add_node(side_20ft_detect_node)
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"imu_anti_smash_node 异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁时上报异常
        try:
            side_20ft_detect_node.destroy_node()

            cabin_det_queue.close()
            cabin_det_queue.cancel_join_thread()
            cabin_res_queue.close()
            cabin_res_queue.cancel_join_thread()

            camlidar_det_queue.close()
            camlidar_det_queue.cancel_join_thread()
            lock_res_queue.close()
            lock_res_queue.cancel_join_thread()

            if cabin_det_worker.is_alive():
                cabin_det_worker.close()
                cabin_det_worker.kill()
            if side_safe_woker.is_alive():
                side_safe_woker.close()
                side_safe_woker.kill()

        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e} \n StackTrace: {traceback.format_exc()}")

        if rclpy.ok():
            rclpy.shutdown()

        pm.stop()
