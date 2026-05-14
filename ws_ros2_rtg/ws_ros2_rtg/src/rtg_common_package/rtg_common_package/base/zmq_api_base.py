from logging import Logger
import queue
import threading
import time
import zmq
import rclpy
from py_common_package.meta_class import SingletonABCMeta
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from ..data_objects.enums.api_enum import ApiMsgNameEnum
from rtg_dao_package.entity import ApiConfig

from ..data_objects.api_msg import T, ApiMsg, Heartbeat
from ..loggers.db_logger import ApiMsgRecorder, Db_handler, Db_logger
from ..service.api_msg_service import ApiMsgCache, ApiMsgDispatcher


class ZmqApiNodeBase(SingletonABCMeta):
    __context: zmq.Context | None = None

    @property
    def ZContext(cls) -> zmq.Context:
        """只读上下文访问属性"""
        if cls.__context is None:
            cls.__context = zmq.Context()
            print("ZeroMQ Context 已初始化")
        return cls.__context

    def __init__(self, api_config: ApiConfig, ros_node: Node):
        self.ros2_node = ros_node
        self.config: ApiConfig = api_config
        self.msg_recorder: ApiMsgRecorder = ApiMsgRecorder()
        self.logger: Logger = Db_logger
        self.msg_dispatcher: ApiMsgDispatcher = ApiMsgDispatcher()
        self.msg_cache: ApiMsgCache = self.msg_dispatcher.api_msg_cache
        # self.recv_interval: float = api_config.recv_interval / 1000
        self.default_receiver: str = api_config.default_receiver
        self._send_queue: queue.Queue[str] = queue.Queue(maxsize=1000)
        self.stoped = True

        self.msg_publisher: zmq.Socket | None = None
        if api_config.zmq_bind_url:
            self.msg_publisher = self.ZContext.socket(zmq.SocketType.PUB)
            self.msg_publisher.bind(api_config.zmq_bind_url)
            # self.msg_publisher.setsockopt(zmq.SNDTIMEO, 10000)

        self.msg_subscriber: zmq.Socket | None = None
        self.main_work_thread: threading.Thread | None = None
        if api_config.zmq_connect_url:
            self.msg_subscriber = self.ZContext.socket(zmq.SocketType.SUB)
            self.msg_subscriber.setsockopt_string(zmq.SUBSCRIBE, "")
            self.msg_subscriber.connect(api_config.zmq_connect_url)
            self.main_work_thread = threading.Thread(
                target=self._receive, args=(self.msg_subscriber,), daemon=True
            )

        self.broadcast_subscriber: zmq.Socket | None = None
        self.broadcast_work_thread: threading.Thread | None = None
        if api_config.zmq_boardcast_pub_url:
            self.broadcast_subscriber = self.ZContext.socket(zmq.SocketType.SUB)
            self.broadcast_subscriber.setsockopt_string(zmq.SUBSCRIBE, "")
            self.broadcast_subscriber.connect(api_config.zmq_boardcast_pub_url)
            self.broadcast_work_thread = threading.Thread(
                target=self._receive, args=(self.broadcast_subscriber,), daemon=True
            )

        self.send_threading = threading.Thread(target=self._send_loop, daemon=True)

    def _receive(self, subscriber: zmq.Socket):
        while not self.stoped:
            try:
                msg_json: str = subscriber.recv_string()
                self.msg_dispatcher.dispatch(msg_json, self)
            except zmq.error.ContextTerminated as e:
                Db_logger.warning(f"ZmqApi[{self.config.name}] {e}")
            except Exception as e:
                Db_logger.exception(f"ZmqApi[{self.config.name}] receive msg error: {e}")

    def _send_loop(self):
        while not self.stoped:
            try:
                msg_str = self._send_queue.get()
                self._send_queue.task_done()
                self.msg_publisher.send_string(msg_str)
            except zmq.error.ContextTerminated as e:
                Db_logger.warning(f"ZmqApi[{self.config.name}] {e}")
            except Exception as e:
                Db_logger.error(f"ZmqApi[{self.config.name}] send loop error: {e}")

    def send_msg(self, message: ApiMsg, need_recorde: bool = False):
        try:
            self._send_queue.put(message.model_dump_json(), block=False)
            if need_recorde:
                self.msg_cache.set_msg(message)
        except queue.Full:
            Db_logger.warning(
                f"ZmqApi[{self.config.name}] send queue full, dropping message"
            )
        except AttributeError as e:
            raise
        except Exception as e:
            Db_logger.exception(f"ZmqApi[{self.config.name}] send msg error: {e}")

    def start(self, use_custom_loop=True, freq=0.04, spin_interval=0):
        self.stoped = False
        self.send_threading.start()
        if self.main_work_thread:
            self.main_work_thread.start()
        if self.broadcast_work_thread:
            self.broadcast_work_thread.start()

        try:
            if use_custom_loop:
                from rtg_common_package.ros_custom_loop import run_ros_custom_loop

                run_ros_custom_loop(
                    self.ros2_node, freq=freq, spin_interval=spin_interval
                )
            else:
                # from rclpy.executors import MultiThreadedExecutor
                from rtg_common_package.custom_ros_executor import (
                    CustomMultiThreadedExecutor,
                )

                executor = CustomMultiThreadedExecutor(num_threads=32)
                executor.add_node(self.ros2_node)
                executor.spin()

        except KeyboardInterrupt:
            print("Caught KeyboardInterrupt, shutting down nodes...")
        except ExternalShutdownException:
            print("Caught ExternalShutdownException, shutting down nodes...")
        except Exception as e:
            Db_logger.exception(f"ZmqApi[{self.config.name}] main loop error: {e}")
        finally:
            if not self.stoped:
                self.close()
            if rclpy.ok():
                rclpy.shutdown()

    def close(self):
        if self.stoped:
            return
        self.stoped = True
        if self.msg_subscriber:
            self.msg_subscriber.close()
        if self.msg_publisher:
            self.msg_publisher.close()
        if self.broadcast_subscriber:
            self.broadcast_subscriber.close()

        self.ZContext.term()

        self.ros2_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("ZeroMQ Context 已关闭")

        self.msg_dispatcher.work_thread_pool.shutdown(wait=True)

        self.send_threading.join(timeout=3)
        if self.main_work_thread:
            self.main_work_thread.join(timeout=3)
        if self.broadcast_work_thread:
            self.broadcast_work_thread.join(timeout=3)
        Db_handler.close()
        self.msg_recorder.close()

    def create_send_msg(
        self, msg_name: ApiMsgNameEnum, receiver: str, data: T
    ) -> ApiMsg[T]:
        return ApiMsg.create_default_send(
            msg_name=msg_name,
            sender=self.config.sender_name,
            receiver=receiver,
            crane_id=self.config.crane_id,
            data=data,
        )


class ZmqApiNodeBaseWithHeartbeat(ZmqApiNodeBase):
    def __init__(self, api_config: ApiConfig, ros_node):
        super().__init__(api_config, ros_node)
        self.heartbeat_count = 0
        # self.heartbeat_thread = threading.Thread(target=self.__heartbeat, daemon=True)
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        self.hb_timer = ros_node.create_timer(0.1, self.__heartbeat, MutuallyExclusiveCallbackGroup())
        self.bef_time = time.perf_counter()
    
    # def start(self, use_custom_loop=True, freq=0.04, spin_interval=0):
    #     self.heartbeat_thread.start()
    #     super().start(use_custom_loop, freq, spin_interval)

    def __heartbeat(self):
        self.heartbeat_count += 1
        if self.heartbeat_count > 9999:
            self.heartbeat_count = 1

        data = Heartbeat(heartbeat=self.heartbeat_count)
        heartbeat_msg: ApiMsg[Heartbeat] = self.create_send_msg(
            msg_name=ApiMsgNameEnum(f"{self.config.sender_name}000"),
            receiver=self.config.default_receiver,
            data=data,
        )

        if self.heartbeat_count % 100 == 0:
            self.msg_cache.set_msg(heartbeat_msg)

        now = time.perf_counter()
        gap = now - self.bef_time
        if (gap > 0.5):
            self.logger.warning(f"hb timeout {gap}")
        self.bef_time = now
        self.send_msg(heartbeat_msg)