from multiprocessing import Queue
import multiprocessing

from algl_person_detect_package.data import DetectWorkerContext

from algl_person_detect_package.process.gantry_detect_process import GantryDetectProcess
from algl_person_detect_package.utils.enum import CameraViewType

from algl_person_detect_package.node.algl_person_detect_gantry_node_TEST import PersonDetectGantryNode
import rclpy


def run_single_node(args=None):
    from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
    from rclpy import node
    import sys

    camera_overhead_groups = [19, 20] # C8,C9 俯视
    camera_sideview_groups = [38, 39] # C22、C23 侧视

    maxsize = 1
    overhead_contexts = []
    sideview_contexts = []
    
    index = 0
    for camera_id in camera_overhead_groups:
        index += 1
        input_queue: Queue = Queue(maxsize)
        output_queue: Queue= Queue(maxsize)
        overhead_contexts.append(DetectWorkerContext(
            camera_id=str(camera_id),
            worker_id=index,
            input_queue=input_queue,
            output_queue=output_queue,
        ))

    for camera_id in camera_sideview_groups:
        index += 1
        input_queue: Queue = Queue(maxsize)
        output_queue: Queue= Queue(maxsize)
        sideview_contexts.append(DetectWorkerContext(
            camera_id=str(camera_id),
            worker_id=index,
            input_queue=input_queue,
            output_queue=output_queue,
        ))

    process_list = []
    overhead_process = GantryDetectProcess(CameraViewType.OVERHEAD, overhead_contexts)
    process_list.append(overhead_process)

    sideview_process = GantryDetectProcess(CameraViewType.SIDEVIEW, sideview_contexts)
    process_list.append(sideview_process)

    for p in process_list:
        p.start()
        pass

    rclpy.init(args=args)   
    logger = node.get_logger("person_detect_node")
    person_detect_node = PersonDetectGantryNode(overhead_contexts + sideview_contexts)
    # executor = MultiThreadedExecutor(num_threads=4)  # 4个线程
    # executor.add_node(person_detect_node)

    # 注意：信号处理器现在由exception_reporter自动注册和管理
    # 不需要手动注册信号处理器
    try:
        # from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        # run_ros_custom_loop(person_detect_node, freq=0.1, spin_interval=0)  # 降低频率，减少系统负载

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
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")
        
        # 强制终止所有worker进程
        for p in process_list:
            if p.is_alive():
                p.terminate()
                p.join(timeout=2)  # 等待2秒
                if p.is_alive():
                    p.kill()  # 强制杀死
                    p.join()
        
        if rclpy.ok():
            rclpy.shutdown()

def main():
    multiprocessing.set_start_method('spawn')
    run_single_node()

if __name__ == "__main__":
    main()