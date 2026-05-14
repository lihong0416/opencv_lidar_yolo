import traceback
from rclpy import node


from rclpy.executors import ExternalShutdownException
import rclpy
from .plc_publisher import PlcApiSubscriber


def run_single_node(args):
    rclpy.init(args=args)
    logger = node.get_logger(f"rtg_plc_node")

    plc_subscriber = PlcApiSubscriber()

    try:
        plc_subscriber.start(use_custom_loop=False, freq=plc_subscriber.node.timer_period, spin_interval=0)
    except KeyboardInterrupt:
        logger.info("Caught KeyboardInterrupt, shutting down nodes...")
    except ExternalShutdownException:
        logger.info("外部请求节点关闭，正常退出")
    except Exception as e:
        logger.error(f"PLC节点异常退出: {e}  \n StackTrace: {traceback.format_exc()}")
