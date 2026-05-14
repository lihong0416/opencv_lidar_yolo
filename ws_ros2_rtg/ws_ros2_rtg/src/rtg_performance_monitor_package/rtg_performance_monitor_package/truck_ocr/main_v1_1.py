import os
from algl_truck_ocr_package.data import DetectWorkerContext
from algl_truck_ocr_package.data import WorkerType
from algl_truck_ocr_package.process.algl_truck_image_process import TruckOCRProcess
import rclpy
from multiprocessing import Queue

from rtg_performance_monitor_package.truck_ocr.truck_ocr_node_v1_1 import PrefTruckOcrNode 

def main():
    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init()
    logger = node.get_logger("algl_truck_ocr_node_node")
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    # os.environ['OMP_NUM_THREADS'] = '8'

    contexts: list[DetectWorkerContext] = []

    # 集卡分类
    contexts.append(
        DetectWorkerContext(
            camera_id="38", # C22
            worker_id=0,
            worker_type=WorkerType.TRUCK_CLS_WORKER,
            input_queue=Queue(maxsize=1),
            output_queue=Queue(maxsize=1)
        )
    )

    # 20尺箱识别
    contexts.append(
        DetectWorkerContext(
            camera_id="23", # C12
            worker_id=0,
            worker_type=WorkerType.TRUCK_OCR_WORKER,
            input_queue=Queue(maxsize=1),
            output_queue=Queue(maxsize=1)
        )
    )

    # 40尺箱识别
    contexts.append(
        DetectWorkerContext(
            camera_id="24", # C13
            worker_id=0,
            worker_type=WorkerType.TRUCK_OCR_WORKER,
            input_queue=Queue(maxsize=1),
            output_queue=Queue(maxsize=1)
        )
    )

    truck_ocr_process = TruckOCRProcess(contexts)
    truck_ocr_process.start()

    truck_ocr_node = PrefTruckOcrNode(contexts)
    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(truck_ocr_node, freq=0.1, spin_interval=0)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"truck_ocr_node启动失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        truck_ocr_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

        for c in contexts:
            try:
                c.input_queue.close()
                c.output_queue.close()

                c.input_queue.cancel_join_thread()
                c.output_queue.cancel_join_thread()
            except:
                pass

        if truck_ocr_process.is_alive():
            truck_ocr_process.close()
        truck_ocr_process.kill()  