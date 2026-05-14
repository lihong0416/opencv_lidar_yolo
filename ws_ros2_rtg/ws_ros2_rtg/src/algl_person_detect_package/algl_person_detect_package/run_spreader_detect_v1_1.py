from multiprocessing import Queue
import multiprocessing

from algl_person_detect_package.process.spreader_detect_process import SpreaderDetectProcess
from algl_person_detect_package.node.algl_person_detect_spreader_node_v1_1 import PersonDetectSpreaderNode
from algl_person_detect_package.data import DetectWorkerContext
import rclpy

def run_single_node(args=None):
    from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
    from rclpy import node
    import sys

    # 追求及时性：队列容量设为1，只保留当前帧和准备处理的帧

    camera_groups = [
        # 12, # C1
        # 13, # C2
        15, # C4
        16, # C5
        17, # C6
        18 # C7
    ]

    maxsize = 1
    contexts = []
    
    for index, camera_id in enumerate(camera_groups):
        input_queue: Queue = Queue(maxsize)
        output_queue: Queue= Queue(maxsize)
        contexts.append(DetectWorkerContext(
            camera_id=str(camera_id),
            worker_id=index,
            input_queue=input_queue,
            output_queue=output_queue,
        ))

    process_list = []
    # 暂时一个进程对应多个Worker线程
    process = SpreaderDetectProcess(contexts)
    process_list.append(process)

    for p in process_list:
        p.start()
        pass

    rclpy.init(args=args)   
    logger = node.get_logger("person_detect_node")
    person_detect_node = PersonDetectSpreaderNode(contexts)
    # executor = MultiThreadedExecutor(num_threads=4)  # 4个线程
    # executor.add_node(person_detect_node)

    # 注意：信号处理器现在由exception_reporter自动注册和管理
    # 不需要手动注册信号处理器
    try:
        # from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        # run_ros_custom_loop(person_detect_node, freq=0.04, spin_interval=0)  # 降低频率，减少系统负载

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
        for w in process_list:
            if w.is_alive():
                w.terminate()
                w.join(timeout=2)  # 等待2秒
                if w.is_alive():
                    w.kill()  # 强制杀死
                    w.join()
        
        if rclpy.ok():
            rclpy.shutdown()

def main():
    multiprocessing.set_start_method('spawn')
    run_single_node()

if __name__ == "__main__":
    main()