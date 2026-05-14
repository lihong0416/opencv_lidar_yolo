from multiprocessing import Queue
import multiprocessing
import os
from algl_truck_ocr_package.node.algl_truck_ocr_node import TruckOCRNode
from algl_truck_ocr_package.process.algl_truck_image_process import TruckOCRProcess
from algl_truck_ocr_package.data import DetectWorkerContext, WorkerType
from .truck_ocr_test_node import TruckOCRTestNode
import rclpy

def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node
    rclpy.init(args=args)
    logger = node.get_logger("algl_truck_ocr_node_node")
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
    # os.environ['OMP_NUM_THREADS'] = '8'
    # 抑制 FFmpeg 的警告信息（如 [mp2 @ ...] Header missing）
    os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'  # 只显示致命错误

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

    # 使用测试节点替代原节点
    truck_ocr_node = TruckOCRTestNode(contexts)

    try:
        # 启动视频模拟器
        if truck_ocr_node.camera_emulator:
            # 项目根目录的debug_img_save/test路径
           
            video_path_23 = "/home/dnt/ws_ros2_rtg/debug_img_save/test/12_1.mp4"
            video_path_24 = "/home/dnt/ws_ros2_rtg/debug_img_save/test/13_1.mp4"

            truck_ocr_node.camera_emulator.start(
                0.1, camera_id=23, video_source=video_path_23, delay=5.0
            )
            truck_ocr_node.camera_emulator.start(
                0.1, camera_id=24, video_source=video_path_24, delay=5.0
            )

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
            
def main():
    multiprocessing.set_start_method("spawn", force=True)  # 确保使用 spawn 方法启动子进程
    run_single_node()
    
if __name__ == "__main__":
    main()