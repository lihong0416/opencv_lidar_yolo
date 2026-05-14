import traceback
from py_common_package.meta_class import Singleton
from rtg_common_package.base.imu_base import ImuBase
from rtg_dao_package.entity_manager import ImuDao


from rclpy import node
import multiprocessing


from rclpy.executors import MultiThreadedExecutor
import rclpy
from ..devices.imu_factory import ImuFactory
from rtg_dao_package.entity import ImuConfig
from .imu_publisher import ImuPublisher


def run_node(args, config: ImuConfig):
    rclpy.init(args=args)
    logger = node.get_logger(f"imu_node_{config.id}")

    device: ImuBase = ImuFactory.Create(config)

    try:
        device.connect()
    except Exception as e:
        logger.error(f"[IMU({config.id})建立连接失败。][{e}]")

    publisher_node = ImuPublisher(device)

    executor = MultiThreadedExecutor()
    executor.add_node(publisher_node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except Exception as e:
        print(f"IMU({config.id})节点异常退出: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        device.close()
        publisher_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


class ImuNodeManager(metaclass=Singleton):
    def __init__(self):
        self.device_configs: dict[int, ImuConfig] = {}
        self.imu_dao: ImuDao = ImuDao()
        self.logger = node.get_logger("imu_node_manager")
        self.__init_configs()

    def __init_configs(self):
        self.device_configs = {
            config.id: config for config in self.imu_dao.filter_all_by(enabled=True)
        }

    def run_all(self, args):
        multiprocessing.set_start_method("spawn", force=True)  # 确保使用 spawn 方法启动子进程
        processes: list[multiprocessing.Process] = []
        for id, config in self.device_configs.items():
            p = multiprocessing.Process(target=run_node, args=(args, config))
            p.start()
            processes.append(p)

        for p in processes:
            try:
                p.join()
            except Exception as e:
                print(f"任务异常: {e}")

        self.logger.info("IMU节点已完全停止运行")
