import sys
import traceback
from py_common_package.utils.time_util import to_dt
from rtg_main_package.api.visualization_api import VisualizationApi
from rtg_main_package.ros2.visualization_api_node import VisualizationApiNode
from rtg_dao_package.entity_manager import ApiConfigDao
from rtg_dao_package.entity import ApiConfig
from py_common_package.system.performance_monitor import calc_exec_time
from rtg_algorithm_interfaces.msg import GantryPosMsg
import time
from loguru import logger

# logger.remove()
# log_format = (
#     "<green>{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} - {message}</green>"
# )
# logger.add(
#     sys.stdout,
#     colorize=True,
#     format=log_format,
#     level="DEBUG",
# )


class VisApiTester(VisualizationApi):
    def __init__(self):
        api_dao: ApiConfigDao = ApiConfigDao()
        api_config: ApiConfig = api_dao.get_by_id(2)
        super().__init__(api_config, VisualizationApiNode())
        self.pub_015_last_time = time.time()

    # @calc_exec_time()
    def renew_VI015(self):
        now = time.time()
        interval = (now - self.pub_015_last_time) * 1000
        if interval > 105:
            self.logger.debug(
                f"[gp_publish_interval][{to_dt(self.pub_015_last_time)} -> {to_dt(now)}] gap={int(interval)} ms"
            )
        self.pub_015_last_time = now

        super().renew_VI015()


import rclpy
from rclpy.executors import ExternalShutdownException

rclpy.init()
tester: VisApiTester = VisApiTester()

try:
    tester.start(use_custom_loop=False)
except KeyboardInterrupt:
    print("Caught KeyboardInterrupt, shutting down nodes...")
except ExternalShutdownException:
    print("外部请求节点关闭，正常退出")
except Exception as e:
    print(f"PLC节点异常退出: {e}  \n StackTrace: {traceback.format_exc()}")
