import traceback
from py_common_package.meta_class import Singleton
from rtg_common_package.loggers.db_logger import Db_logger
from rtg_common_package.ros_custom_loop import run_ros_custom_loop
from rtg_dao_package.entity_manager import CameraDao


import multiprocessing


from rtg_dao_package.entity import CameraConfig
from .camera_publisher import CameraPublisher


def run_node(args, config: CameraConfig):
    import rclpy

    rclpy.init(args=args)

    publisher_node = CameraPublisher(config)

    try:
        run_ros_custom_loop(publisher_node, freq=0.04, spin_interval=0)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")
    except Exception as e:
        msg = f"CAMERA({config.id})节点异常退出: {e} \n StackTrace: {traceback.format_exc()}"
        print(msg)
        Db_logger.exception(msg)

    finally:
        # device.close()
        publisher_node.destroy_node()
        # service_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print(f"Camera{config.id} node closed")
        # raise KeyboardInterrupt("subprosess closed")


class CameraNodeManager(metaclass=Singleton):
    def __init__(self):
        self.device_configs: dict[int, CameraConfig] = {}
        self.camera_dao: CameraDao = CameraDao()
        self.__init_configs()

    def __init_configs(self):
        self.device_configs = {
            config.id: config for config in self.camera_dao.filter_all_by(enabled=True)
        }

    def run_all(self, args):
        multiprocessing.set_start_method(
            "spawn", force=True
        )  # 确保使用 spawn 方法启动子进程
        processes: list[multiprocessing.Process] = []
        for id, config in self.device_configs.items():
            p = multiprocessing.Process(
                name=f"Camera{config.id}_process", target=run_node, args=(args, config)
            )
            p.start()
            processes.append(p)

        for p in processes:
            try:
                p.join()  # 取结果，若子进程有异常可在此处抛出
            except Exception as e:
                msg = f"相机进程未知异常: {e} \n StackTrace: {traceback.format_exc()}"
                print(msg)
                Db_logger.exception(msg)

        print("相机节点已完全停止运行")
