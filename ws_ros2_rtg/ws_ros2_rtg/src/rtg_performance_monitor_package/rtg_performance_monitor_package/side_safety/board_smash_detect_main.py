import traceback
from .board_smash_detect_node import PrefBoardSmashDetectNode as BoardSmashDetNode
from algl_side_safety_package.workers.process_board_smash import BoardSmashProcess
import rclpy


def main():
    from py_common_package.data_objects.enums import SysResourcesEnum
    from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    pm = ProcessPerformanceMonitor()
    pm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory | SysResourcesEnum.gpu)

    import multiprocessing

    multiprocessing.set_start_method("spawn")

    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    rclpy.init()
    logger = node.get_logger("BoardSmashDetNode")
    smash_img_queue = multiprocessing.Queue(maxsize=3)
    smash_res_queue = multiprocessing.Queue(maxsize=3)

    _worker = BoardSmashProcess(input_queue=smash_img_queue, output_queue=smash_res_queue)
    _worker.start()

    imu_anti_smash_node = BoardSmashDetNode(c22_smash_img_q=smash_img_queue, c22_smash_res_q=smash_res_queue)

    try:
        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

        executor = CustomMultiThreadedExecutor()
        executor.add_node(imu_anti_smash_node)
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"imu_anti_smash_node 异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        # 确保节点销毁时上报异常
        try:
            imu_anti_smash_node.destroy_node()

            smash_img_queue.close()
            smash_img_queue.cancel_join_thread()
            smash_res_queue.close()
            smash_res_queue.cancel_join_thread()
            if _worker.is_alive():
                _worker.close()
                _worker.kill()

        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e} \n StackTrace: {traceback.format_exc()}")
        if rclpy.ok():
            rclpy.shutdown()

        pm.stop()
