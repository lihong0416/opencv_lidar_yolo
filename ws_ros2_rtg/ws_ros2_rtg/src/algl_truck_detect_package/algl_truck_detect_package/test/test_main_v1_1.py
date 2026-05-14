import os
from algorithms_package.algl_utils.config_util import get_algl_config_for_package
from algl_truck_detect_package.data_objects import TruckDetectInput, TruckCarNumInput
import rclpy
import multiprocessing

from rtg_common_package.base.process_base import AlglProcessIOHelper, AlglProcessContext
from rtg_common_package.app_utils import *
from .algl_truck_detect_mul_node_v1_1 import TruckDetectNode
from rclpy.executors import ExternalShutdownException
from rclpy import node
from .truck_id_process import TruckIDProcess
from .truck_detect_process import TruckDetectProcess
from py_common_package.shared_memory_pool import cleanup_stale_shm
from algorithms_package.configs.algl_config_base import AlglTruckDetectConfig

ALGL_CONFIG: AlglTruckDetectConfig = get_algl_config_for_package("algl_truck_detect_package")


def main(args=None):
    multiprocessing.set_start_method("spawn")
    cleanup_stale_shm(["test_truck_", "test_car_num_"])

    rclpy.init(args=args)
    logger = node.get_logger("algl_truck_detect_node")

    cameras_ids = ALGL_CONFIG.CAMERA_ID_TUPLE

    # --- 1. 通用 IO 创建 ---
    detect_input_queues, detect_output_queues, detect_shm_pools = create_io_dicts(
        name_prefix="test_truck_",
        ids=cameras_ids,
        shapes=ALGL_CONFIG.CAMERA_SHAPES,
        queue_maxsize=1,
    )
    car_num_input_queues, car_num_output_queues, car_num_shm_pools = create_io_dicts(
        name_prefix="test_car_num_",
        ids=cameras_ids,
        shapes={**ALGL_CONFIG.CAMERA_SHAPES, "38": (1525, 3530, 3)},
        queue_maxsize=1,
    )

    detect_process_io_helper: AlglProcessIOHelper[TruckDetectInput] = AlglProcessIOHelper(
        detect_input_queues, detect_shm_pools
    )
    car_num_process_io_helper: AlglProcessIOHelper[TruckCarNumInput] = AlglProcessIOHelper(
        car_num_input_queues, car_num_shm_pools
    )

    
    # --- 2. 通用：从 AlglProcessContext 启多个进程 ---
    def make_detect_context(cid: str) -> AlglProcessContext:
        return AlglProcessContext(
            input_queue_dict={cid: detect_input_queues[cid]},
            output_queue_dict={cid: detect_output_queues[cid]},
            shm_pools={cid: detect_shm_pools[cid]},
            process_id=cid,
        )

    def make_detect_process(ctx: AlglProcessContext) -> TruckDetectProcess:
        return TruckDetectProcess(
            ctx,
            car_num_process_io_helper,
            ALGL_CONFIG,
        )

    detect_processes = start_processes_from_contexts(
        context_factory=make_detect_context,
        process_factory=make_detect_process,
        ids=cameras_ids,
    )

    # car_num 进程单独建一个 context 即可
    car_num_context = AlglProcessContext(
        input_queue_dict=car_num_input_queues,
        output_queue_dict=car_num_output_queues,
        shm_pools=car_num_shm_pools,
        process_id="car_num",
    )
    car_num_process = TruckIDProcess(
        car_num_context,
        ALGL_CONFIG,
    )
    car_num_process.start()

    all_processes = list(detect_processes) + [car_num_process]

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    truck_detect_node = TruckDetectNode(
        detect_process_io_helper,
        detect_output_queues,
        car_num_output_queues,
    )

    try:
        if truck_detect_node.camera_emulator:
            truck_detect_node.camera_emulator.start(
                0.04, camera_id=19, video_source="/home/dnt/ws_ros2_rtg/src/algl_truck_detect_package/test_videos/20260119/C8.dav", delay=5.0
            )
            truck_detect_node.camera_emulator.start(
                0.04, camera_id=20, video_source="/home/dnt/ws_ros2_rtg/src/algl_truck_detect_package/test_videos/20260119/C9.dav", delay=5.0
            )
            truck_detect_node.camera_emulator.start(
                0.04, camera_id=38, video_source="/home/dnt/ws_ros2_rtg/src/algl_truck_detect_package/test_videos/20260119/C22.dav", delay=5.0
            )
            # truck_detect_node.camera_emulator.start(
            #     0.04, camera_id=19, video_source="/home/dnt/ws_ros2_rtg/src/algl_truck_detect_package/test_videos/前20/C2_20r_drop.dav", delay=5.0
            # )

        from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

        executor = CustomMultiThreadedExecutor()
        executor.add_node(truck_detect_node)
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"algl_truck_detect_node 启动失败: {e}")
        import traceback

        traceback.print_exc()
    finally:
        print("开始清理资源...")
        # 1) ROS 节点 + shutdown
        cleanup_ros_node_and_shutdown(truck_detect_node)

        # 2) 队列
        cleanup_queues(
            [
                detect_input_queues,
                detect_output_queues,
                car_num_input_queues,
                car_num_output_queues,
            ]
        )

        # 3) shm
        cleanup_shm_pools(
            [
                detect_shm_pools,
                car_num_shm_pools,
            ]
        )

        # 4) 进程
        cleanup_processes(all_processes)

        print("所有资源清理完成")

if __name__ == "__main__":
    main()
