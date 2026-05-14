from multiprocessing import Queue
import multiprocessing
from algl_spreader_collision_detect_package.data_base import SpreaderCollisionWorkerContext
from algl_spreader_collision_detect_package.workers.laser_detect_process import LaserDetectProcess
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy import node

from rtg_performance_monitor_package.spreader_collision.spreader_collision_detect_node import (
    PrefSpreaderCollisionDetectNode as SpreaderCollisionDetectNode,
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
    logger = node.get_logger("algl_spreader_collision_detect_node")

    worker_contexts: list[SpreaderCollisionWorkerContext] = []

    index = 0
    for device_id in [40, 41, 42, 43, 44, 45]:
        index += 1
        input_queue: Queue = Queue(1)
        output_queue: Queue= Queue(1)
        worker_contexts.append(SpreaderCollisionWorkerContext(
            device_id=device_id,
            worker_id=index,
            input_queue=input_queue,
            output_queue=output_queue,
        ))

    spreader_collision_detect_node = SpreaderCollisionDetectNode(worker_contexts)

    # 启动激光点云处理线程
    laser_worker = LaserDetectProcess(
       worker_contexts
    )
    laser_worker.start()
    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
        executor = CustomMultiThreadedExecutor()
        executor.add_node(spreader_collision_detect_node)
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"spreader_collision_detect_node启动失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 确保节点销毁时上报异常
        try:
            spreader_collision_detect_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()

        for ctx in worker_contexts:
            try:
                ctx.input_queue.close()
                ctx.input_queue.cancel_join_thread()

                ctx.output_queue.close()
                ctx.output_queue.cancel_join_thread()
            except Exception:
                pass

        if laser_worker.is_alive():
            laser_worker.close()
            laser_worker.kill()