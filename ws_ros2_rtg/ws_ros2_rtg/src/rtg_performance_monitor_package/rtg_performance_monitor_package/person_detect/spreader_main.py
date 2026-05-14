from multiprocessing import Queue
import multiprocessing
from .person_detect_spreader_node import PrefPersonDetectSpreaderNode as PersonDetectSpreaderNode
import rclpy

from algl_person_detect_package.data import DetectWorkerContext
from algl_person_detect_package.process.person_detect_worker import PersonDetectWorker


def main():
    from py_common_package.data_objects.enums import SysResourcesEnum
    from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    pm = ProcessPerformanceMonitor()
    pm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory | SysResourcesEnum.gpu)

    multiprocessing.set_start_method("spawn", force=True)
    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    # 追求及时性：队列容量设为1，只保留当前帧和准备处理的帧

    camera_groups = [
        # 12, # C1
        # 13, # C2
        15,  # C4
        16,  # C5
        17,  # C6
        18,  # C7
    ]

    maxsize = 1
    contexts = []

    for index, camera_id in enumerate(camera_groups):
        input_queue: Queue = Queue(maxsize)
        output_queue: Queue = Queue(maxsize)
        contexts.append(
            DetectWorkerContext(
                camera_id=str(camera_id),
                worker_id=index,
                input_queue=input_queue,
                output_queue=output_queue,
            )
        )

    workers = [PersonDetectWorker(context) for context in contexts]
    for w in workers:
        w.start()
        pass

    rclpy.init()
    logger = node.get_logger("person_detect_node")
    person_detect_node = PersonDetectSpreaderNode(contexts)
    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

        executor = CustomMultiThreadedExecutor()
        executor.add_node(person_detect_node)
        executor.spin()
    except KeyboardInterrupt:
        logger.info("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        logger.info("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"person_detect_node启动失败, {e}")
    finally:
        # 确保节点销毁时上报异常
        try:
            person_detect_node.destroy_node()

            for c in contexts:
                for q in [c.input_queue, c.output_queue]:
                    q.close()
                    q.cancel_join_thread()

            # 强制终止所有worker进程
            for p in workers:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2)  # 等待2秒
                    if p.is_alive():
                        p.kill()  # 强制杀死
                        p.join()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")

        if rclpy.ok():
            rclpy.shutdown()

        pm.stop()
