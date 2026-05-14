import multiprocessing
from .person_detect_gantry_node import PrefPersonDetectGantryNode as PersonDetectGantryNode
from algl_person_detect_package.data import DetectWorkerContext
from algl_person_detect_package.process.gantry_detect_process import GantryDetectProcess
from algl_person_detect_package.utils.enum import CameraViewType
import rclpy


def main():
    from py_common_package.data_objects.enums import SysResourcesEnum
    from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    pm = ProcessPerformanceMonitor()
    pm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory | SysResourcesEnum.gpu)

    multiprocessing.set_start_method("spawn")
    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    camera_overhead_groups = [19, 20]  # C8,C9 俯视
    camera_sideview_groups = [38, 39]  # C22、C23 侧视

    maxsize = 1
    overhead_contexts = []
    sideview_contexts = []

    index = 0
    for camera_id in camera_overhead_groups:
        index += 1
        input_queue: multiprocessing.Queue = multiprocessing.Queue(maxsize)
        output_queue: multiprocessing.Queue = multiprocessing.Queue(maxsize)
        overhead_contexts.append(
            DetectWorkerContext(
                camera_id=str(camera_id),
                worker_id=index,
                input_queue=input_queue,
                output_queue=output_queue,
            )
        )

    for camera_id in camera_sideview_groups:
        index += 1
        input_queue: multiprocessing.Queue = multiprocessing.Queue(maxsize)
        output_queue: multiprocessing.Queue = multiprocessing.Queue(maxsize)
        sideview_contexts.append(
            DetectWorkerContext(
                camera_id=str(camera_id),
                worker_id=index,
                input_queue=input_queue,
                output_queue=output_queue,
            )
        )

    process_list = []
    overhead_process = GantryDetectProcess(CameraViewType.OVERHEAD, overhead_contexts)
    process_list.append(overhead_process)

    sideview_process = GantryDetectProcess(CameraViewType.SIDEVIEW, sideview_contexts)
    process_list.append(sideview_process)

    for p in process_list:
        p.start()
        pass

    rclpy.init()
    logger = node.get_logger("person_detect_node")
    person_detect_node = PersonDetectGantryNode(overhead_contexts + sideview_contexts)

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

            for c in overhead_contexts:
                for q in [c.input_queue, c.output_queue]:
                    q.close()
                    q.cancel_join_thread()

            for c in sideview_contexts:
                for q in [c.input_queue, c.output_queue]:
                    q.close()
                    q.cancel_join_thread()

            # 强制终止所有worker进程
            for p in process_list:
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
