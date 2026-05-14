import time
import traceback
from py_common_package.meta_class import Singleton
from rtg_common_package.base.rtk_base import RtkBase
from rtg_dao_package.entity_manager import RtkDao


from rclpy import node
import multiprocessing


from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
import rclpy
from ..devices.rtk_factory import RtkFactory
from rtg_dao_package.entity import RtkConfig
from .rtk_publisher import RtkPublisher


def run_node(args, config: RtkConfig):
    rclpy.init(args=args)
    logger = node.get_logger(f"rtk_node_{config.id}")

    device: RtkBase = RtkFactory.Create(config)

    while True:
        try:
            device.connect()
            break
        except Exception as e:
            logger.error(f"[RTK_{config.id}建立连接失败，{device.retry_timeout}秒后重试。][{e}]")
            time.sleep(device.retry_timeout)


    publisher_node = RtkPublisher(device)

    executor = CustomMultiThreadedExecutor()
    executor.add_node(publisher_node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except Exception as e:
        print(f"RTK_{config.id} 节点异常退出: {e} \n StackTrace: {traceback.format_exc()}")
    finally:
        device.close()
        publisher_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


class RtkNodeManager(metaclass=Singleton):
    def __init__(self):
        self.device_configs: dict[int, RtkConfig] = {}
        self.rtk_dao: RtkDao = RtkDao()
        self.logger = node.get_logger("rtk_node_manager")
        self.__init_configs()

    def __init_configs(self):
        self.device_configs = {
            config.id: config for config in self.rtk_dao.filter_all_by(enabled=True)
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

        self.logger.info("RTK节点已完全停止运行")
