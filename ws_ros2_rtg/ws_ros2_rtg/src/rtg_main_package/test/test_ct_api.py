import multiprocessing
import traceback
from py_common_package.meta_class import Singleton
from rclpy.impl.rcutils_logger import RcutilsLogger
from rclpy.executors import ExternalShutdownException
from rtg_dao_package.entity import ApiConfig
from rtg_dao_package.entity_manager import ApiConfigDao
from rclpy import node
import rclpy


def run_node(args, config: ApiConfig):
    from rtg_common_package.base.zmq_api_base import ZmqApiNodeBase
    from rtg_main_package.api.api_factory import ApiFactory
    rclpy.init(args=args)
    logger = node.get_logger(config.name)

    api: ZmqApiNodeBase = ApiFactory.Create(config)

    try:
        api.start()
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"[ZmqAPI({config.id})异常退出][{e}] \n StackTrace: {traceback.format_exc()}")


class ApiNodeManager(metaclass=Singleton):
    def __init__(self):
        self.api_configs: dict[int, ApiConfig] = {}
        self.api_dao: ApiConfigDao = ApiConfigDao()
        self.logger: RcutilsLogger = node.get_logger("api_node_manager")
        self.__init_configs()

    def __init_configs(self):
        self.api_configs = {config.id: config for config in self.api_dao.get_all()}

    def run_all(self, args):
        multiprocessing.set_start_method("spawn", force=True)  # 确保使用 spawn 方法启动子进程
        processes: list[multiprocessing.Process] = []
        for id, config in self.api_configs.items():
            p = multiprocessing.Process(target=run_node, args=(args, config))
            p.start()
            processes.append(p)

        for p in processes:
            try:
                p.join()
            except Exception as e:
                print(f"任务异常: {e}")

        self.logger.info("API节点已完全停止运行")
