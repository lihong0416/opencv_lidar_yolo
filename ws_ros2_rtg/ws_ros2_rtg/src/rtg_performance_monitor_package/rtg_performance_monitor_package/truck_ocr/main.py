import os
import rclpy
from rtg_performance_monitor_package.truck_ocr.truck_ocr_node import PrefTruckOcrNode
from algl_truck_ocr_package.algl_truck_ocr_mul_node import TruckOcrImageProcess
import multiprocessing


def main():
    from py_common_package.data_objects.enums import SysResourcesEnum
    from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    pm = ProcessPerformanceMonitor()
    pm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory | SysResourcesEnum.gpu)

    multiprocessing.set_start_method("spawn", force=True)
    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    rclpy.init()
    logger = node.get_logger("algl_truck_ocr_node_node")
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    img_queue_list = [multiprocessing.Queue(maxsize=4) for _ in range(3)]
    res_queue_list = [multiprocessing.Queue(maxsize=4) for _ in range(3)]
    truck_ocr_node = PrefTruckOcrNode(img_queue_list, res_queue_list)
    workers = [
        TruckOcrImageProcess(img_queue_list[i], res_queue_list[i], i, truck_ocr_node.ALGL_CONFIG) for i in range(3)
    ]
    for w in workers:
        w.start()

    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

        executor = CustomMultiThreadedExecutor()
        executor.add_node(truck_ocr_node)
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"truck_ocr_node启动失败: {e}")
        import traceback

        traceback.print_exc()
    finally:
        try:
            truck_ocr_node.destroy_node()

            for q in img_queue_list + res_queue_list:
                try:
                    q.close()
                    q.cancel_join_thread()
                except:
                    pass

            for w in workers:
                if w.is_alive():
                    w.close()
                w.kill()
        except:
            pass
        
        if rclpy.ok():
            rclpy.shutdown()

        pm.stop()
