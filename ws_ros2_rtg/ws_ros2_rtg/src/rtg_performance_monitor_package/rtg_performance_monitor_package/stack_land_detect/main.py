from multiprocessing import Queue
import multiprocessing
from algl_stack_land_detect_package.algl_stack_land_detect_mul_node import StackLandImageProcess
from algl_stack_land_detect_package.workers.laser_detect_worker import LaserDetectWorker
import rclpy
from rtg_performance_monitor_package.stack_land_detect.stack_land_detect_node import (
    PrefStackLandDetectNode as StackLandDetectNode,
)


def main():
    from py_common_package.data_objects.enums import SysResourcesEnum
    from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    pm = ProcessPerformanceMonitor()
    pm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory | SysResourcesEnum.gpu)

    multiprocessing.set_start_method("spawn", force=True)
    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    rclpy.init()
    logger = node.get_logger("algl_stack_land_detect_node")

    img_queue_list = [Queue(maxsize=4) for _ in range(4)]
    res_queue_list = [Queue(maxsize=4) for _ in range(4)]

    laser_input_queue: Queue = Queue(maxsize=6)
    laser_output_queue: Queue = Queue(maxsize=1)

    stack_land_detect_node = StackLandDetectNode(img_queue_list, res_queue_list, laser_input_queue, laser_output_queue)
    workers = [
        StackLandImageProcess(img_queue_list[i], res_queue_list[i], i, stack_land_detect_node.ALGL_CONFIG)
        for i in range(4)
    ]
    for w in workers:
        w.start()

    # 启动激光点云处理线程
    laser_worker = LaserDetectWorker(
        laser_input_queue=laser_input_queue,
        laser_output_queue=laser_output_queue,
        device_ids=[40, 41, 42, 43, 44, 45],
    )
    laser_worker.start()
    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

        executor = CustomMultiThreadedExecutor()
        executor.add_node(stack_land_detect_node)
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"stack_land_detect_node启动失败: {e}")
        import traceback

        traceback.print_exc()
    finally:
        # 确保节点销毁时上报异常
        try:
            stack_land_detect_node.destroy_node()
            for q in img_queue_list + res_queue_list:
                try:
                    q.close()
                    q.cancel_join_thread()
                except Exception:
                    pass

            for w in workers:
                if w.is_alive():
                    w.close()
                    w.kill()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()

        pm.stop()
