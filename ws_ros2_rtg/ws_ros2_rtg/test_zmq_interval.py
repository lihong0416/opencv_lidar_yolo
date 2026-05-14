import traceback
from rtg_common_package.service.api_msg_service import (
    ApiMsgDispatcher,
    Api_msg_deserialize,
    ZmqTask,
)
from rtg_common_package.base.zmq_api_base import ZmqApiNodeBase
from rtg_dao_package.entity import ApiConfig, ZmqMsg
import time
import zmq
import rclpy
from datetime import datetime, timedelta, timezone
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rtg_common_package.data_objects.api_msg import ApiMsgNameEnum
from rtg_common_package.loggers.db_logger import Db_logger
import logging

ch = logging.StreamHandler()
ch.setLevel(logging.DEBUG)
# ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
Db_logger.addHandler(ch)

tz = timezone(timedelta(hours=8))


def ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=tz)


def to_dt(s) -> datetime:
    return datetime.fromtimestamp(s, tz=tz)


max_interval = 50


class TestApiMsgDispatcher(ApiMsgDispatcher):
    def __init__(self):
        super().__init__()
        self.last_msg: ZmqMsg | None = None

    def dispatch(self, msg_json: str, work_instance: object):
        try:
            msg = Api_msg_deserialize(msg_json)
            # self.api_msg_cache.set_msg(msg)
            if msg.msg_name not in self.tasks.keys():
                # TODO: do something
                return

            if self.last_msg:
                interval = msg.timestamp - self.last_msg.timestamp
                if interval > max_interval:
                    Db_logger.debug(
                        f"[{msg.msg_uid}][SRC_tp_interval][{ms_to_dt(self.last_msg.timestamp)} -> {ms_to_dt(msg.timestamp)}] gap={int(interval)} ms",
                        extra={"category": "test_zmq_interval"},
                    )

            self.last_msg = msg

            method = self.tasks[msg.msg_name]
            bound_method = method.__get__(work_instance, work_instance.__class__)
            self.work_thread_pool.submit(bound_method, msg)
            # print(f"work_queue: {self.work_thread_pool._work_queue.qsize()}, threads: {len(self.work_thread_pool._threads)}")

        except Exception as e:
            Db_logger.error(
                f"ApiMsgDispatcher dispatch error: {e}",
                extra={"category": "test_zmq_interval"},
                exc_info=True,
            )


class ZmqMsgIntervalTester(ZmqApiNodeBase):
    def __init__(self, api_config: ApiConfig):
        super().__init__(api_config, Node(api_config.name))
        self.msg_dispatcher: TestApiMsgDispatcher = TestApiMsgDispatcher()
        self.last_zmq_recv = time.time()
        self.last_cb_recv = time.time()

    def _receive(self, subscriber: zmq.Socket):
        try:
            while not self.stoped:
                msg_json: str = subscriber.recv_string()
                now = time.time()
                interval = (now - self.last_zmq_recv) * 1000
                self.msg_dispatcher.dispatch(msg_json, self)
                if interval > max_interval and self.msg_dispatcher.last_msg:
                    Db_logger.debug(
                        f"[{self.msg_dispatcher.last_msg.msg_uid}][ZMQ_recv_interval][{to_dt(self.last_zmq_recv)} -> {to_dt(now)}] gap={int(interval)} ms",
                        extra={"category": "test_zmq_interval"},
                    )
                self.last_zmq_recv = now
        except Exception as e:
            Db_logger.error(
                f"ZmqApi[{self.config.name}] receive msg error: {e}",
                extra={"category": "test_zmq_interval"},
                exc_info=True,
            )

    @ZmqTask(ApiMsgNameEnum.MC001)
    def msg_test(self, msg: ZmqMsg):
        now = time.time()
        interval = (now - self.last_cb_recv) * 1000
        if interval > max_interval:
            Db_logger.debug(
                f"[{msg.msg_uid}][CB_interval][{to_dt(self.last_cb_recv)} -> {to_dt(now)}] gap={int(interval)} ms",
                extra={"category": "test_zmq_interval"},
            )
        self.last_cb_recv = now


rclpy.init()
api_config: ApiConfig = ApiConfig()
api_config.crane_id = "TT653"
api_config.default_receiver = "MC"
api_config.zmq_boardcast_pub_url = "tcp://127.0.0.1:9000"
api_config.name = "ZMQ_INTERVAL_TEST_NODE"
api_config.debug = True
tester: ZmqMsgIntervalTester = ZmqMsgIntervalTester(api_config)

try:
    tester.start()
except KeyboardInterrupt:
    print("Caught KeyboardInterrupt, shutting down nodes...")
except ExternalShutdownException:
    print("外部请求节点关闭，正常退出")
except Exception as e:
    print(f"PLC节点异常退出: {e}  \n StackTrace: {traceback.format_exc()}")
