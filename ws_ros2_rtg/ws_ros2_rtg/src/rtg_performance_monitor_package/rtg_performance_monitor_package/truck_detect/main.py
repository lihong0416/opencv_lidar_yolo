from multiprocessing import Queue
import multiprocessing
from algl_truck_detect_package.algl_truck_detect_mul_node import TruckDetectProcess
from algl_truck_detect_package.algl_truck_detect_mul_node import TruckIDProcess
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy import node
from rtg_performance_monitor_package.truck_detect.truck_detect_node import PrefTruckDetectNode as TruckDetectNode


def main():
    from py_common_package.data_objects.enums import SysResourcesEnum
    from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    pm = ProcessPerformanceMonitor()
    pm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory | SysResourcesEnum.gpu)

    multiprocessing.set_start_method("spawn", force=True)
    rclpy.init()
    logger = node.get_logger("algl_truck_detect_node")
    img_queue_list = [Queue(maxsize=3) for _ in range(3)]
    res_queue_list = [Queue(maxsize=3) for _ in range(3)]

    truck_crop_queue_list = [Queue(maxsize=3) for _ in range(3)]
    car_num_res_queue_list = [Queue(maxsize=3) for _ in range(3)]

    truck_detect_node = TruckDetectNode(img_queue_list, res_queue_list, car_num_res_queue_list)
    workers: list[TruckDetectProcess] = [
        TruckDetectProcess(
            img_queue_list[i], res_queue_list[i], truck_crop_queue_list[i], i, truck_detect_node.ALGL_CONFIG
        )
        for i in range(3)
    ]
    for w in workers:
        w.start()

    car_num_rec_worker = TruckIDProcess(truck_crop_queue_list, car_num_res_queue_list, 3, truck_detect_node.ALGL_CONFIG)
    car_num_rec_worker.start()

    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

        executor = CustomMultiThreadedExecutor()
        executor.add_node(truck_detect_node)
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
        try:
            truck_detect_node.destroy_node()

            for q in img_queue_list + res_queue_list + truck_crop_queue_list + car_num_res_queue_list:
                try:
                    q.close()
                    q.cancel_join_thread()
                except Exception:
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
