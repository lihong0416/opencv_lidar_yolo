from datetime import datetime
import logging
import os
import queue
import signal
import threading
import time

from ..data_objects.api_msg import ApiMsg
from py_common_package.meta_class import Singleton

from rtg_dao_package.entity import SysLog, ZmqMsg
from rtg_dao_package.entity_manager import SessionFactory
import traceback


class ThreadedDBLogHandler(logging.Handler):
    def __init__(
        self,
        batch_size=50,
        flush_interval=1,
        queue_size=10000,
        log_file="failed_logs.txt",
    ):
        """
        初始化线程日志处理器
        :param batch_size: 批量写入的日志条数
        :param flush_interval: 缓冲区超时时间（秒）
        """
        super().__init__()
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.queue_size = queue_size
        self.log_file = log_file
        # 日志队列
        self.log_queue = queue.Queue(maxsize=self.queue_size)
        self.running = True

        # 启动后台线程
        self.worker_thread = threading.Thread(target=self._process_logs, daemon=True)
        self.worker_thread.start()

    def _process_logs(self):
        """
        后台线程：从队列中取出日志并批量写入数据库
        """
        buffer = []
        last_flush_time = time.time()

        while self.running:
            try:
                # 从队列中取出日志记录
                log_record = self.log_queue.get_nowait()
                buffer.append(log_record)
            except queue.Empty:
                pass  # 队列空时超时继续检查

            # 条件1：缓冲区满
            # 条件2：达到刷新时间间隔
            if len(buffer) >= self.batch_size or (
                time.time() - last_flush_time >= self.flush_interval
            ):
                if buffer:
                    new_buffer = buffer.copy()  # 避免多线程冲突
                    threading.Thread(target=self._write_to_db_with_retry, args=(new_buffer,)).start()
                    buffer = []
                    last_flush_time = time.time()

            time.sleep(0.001)

        # 处理剩余日志
        if buffer:
            self._write_to_db_with_retry(buffer)

    def _write_to_db_with_retry(self, logs):
        """
        尝试将日志写入数据库，失败时写入文件
        """
        try:
            self._write_to_db(logs)
            return  # 写入成功，返回
        except Exception as e:
            print(f"failed to write logs to database: {e}")
            self._write_to_fallback_file(logs)

    def _write_to_db(self, logs: list[logging.LogRecord]):
        """将日志批量写入数据库"""
        session = SessionFactory()
        try:
            session.bulk_insert_mappings(
                SysLog,
                [
                    {
                        "timestamp": datetime.fromtimestamp(log.created),
                        "log_level": log.levelname,
                        "message": log.getMessage(),
                        "exception": (
                            self.formatter.formatException(log.exc_info)
                            if log.exc_info is not None
                            else None
                        ),
                        "category": getattr(log, "category", None),
                    }
                    for log in logs
                ],
            )
            session.commit()
        except Exception as e:
            print(f"Failed to write logs to database: {e}")
            traceback.print_exc()
            session.rollback()
        finally:
            session.close()

    def _write_to_fallback_file(self, logs: list[logging.LogRecord]):
        try:
            """
            将日志写入本地文件作为备选方案
            """
            with open(self.log_file, "a", encoding="utf-8") as f:
                for log in logs:
                    exc_text = (
                        self.formatter.formatException(log.exc_info)
                        if log.exc_info is not None
                        else None
                    )
                    f.write(
                        f"[{datetime.fromtimestamp(log.created)}][{log.levelname}][{getattr(log, 'category', None)}][{log.getMessage()}][{exc_text}]\n"
                    )
        except Exception as e:
            print(f"Failed to write logs to fallback file: {e}")
            traceback.print_exc()

    def emit(self, record: logging.LogRecord):
        """
        处理一条日志记录：将日志消息加入队列
        """
        try:
            self.log_queue.put_nowait(record)
        except queue.Full:
            print("Log queue is full. Dropping log message.")

    def close(self):
        """
        关闭处理器，停止后台线程并刷新所有日志
        """
        if not self.running:
            return

        self.running = False
        self.worker_thread.join(timeout=3)
        super().close()


class ApiMsgRecorder(metaclass=Singleton):
    def __init__(
        self,
        batch_size=50,
        flush_interval=1,
        queue_size=10000,
        log_file="failed_msgs.txt",
    ):
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.queue_size = queue_size
        self.log_file = log_file
        # 日志队列
        self.msg_queue = queue.Queue(maxsize=self.queue_size)
        self.running = True

        # 启动后台线程
        self.worker_thread = threading.Thread(target=self._process_msgs, daemon=True)
        self.worker_thread.start()

    def _process_msgs(self):
        """
        后台线程：从队列中取出日志并批量写入数据库
        """
        buffer = []
        last_flush_time = time.time()

        while self.running:
            try:
                # 从队列中取出日志记录
                msg = self.msg_queue.get_nowait()
                buffer.append(msg)
            except queue.Empty:
                pass  # 队列空时超时继续检查

            # 条件1：缓冲区满
            # 条件2：达到刷新时间间隔
            if len(buffer) >= self.batch_size or (
                time.time() - last_flush_time >= self.flush_interval
            ):
                if buffer:
                    new_buffer = buffer.copy()
                    threading.Thread(target=self._write_to_db_with_retry, args=(new_buffer,)).start()
                    buffer = []
                    last_flush_time = time.time()

            time.sleep(0.001)

        # 处理剩余日志
        if buffer:
            self._write_to_db_with_retry(buffer)

    def _write_to_db_with_retry(self, msgs):
        """
        尝试将日志写入数据库，失败时写入文件
        """
        try:
            self._write_to_db(msgs)
            return  # 写入成功，返回
        except Exception as e:
            print(f"failed to write msgs to database: {e}")
            traceback.print_exc()
            self._write_to_fallback_file(msgs)

    def _write_to_db(self, msgs: list[ApiMsg]):
        """将日志批量写入数据库"""
        session = SessionFactory()
        try:
            session.bulk_insert_mappings(
                ZmqMsg,
                [
                    msg.model_dump(mode="json") for msg in msgs
                ],
            )
            session.commit()
        except Exception as e:
            print(f"Failed to write ApiMsgs to database: {e}")
            session.rollback()
        finally:
            session.close()

    def _write_to_fallback_file(self, msgs: list[ApiMsg]):
        """
        将日志写入本地文件作为备选方案
        """
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                for msg in msgs:
                    f.write(f"{msg.model_dump_json()}\n")
        except Exception as e:
            print(f"Failed to write ApiMsgs to fallback file: {e}")
            traceback.print_exc()

    def emit(self, msg: ApiMsg):
        """
        处理一条日志记录：将日志消息加入队列
        """
        try:
            self.msg_queue.put_nowait(msg)
        except queue.Full:
            print("ApiMsg queue is full. Dropping ApiMsg message.")

    def close(self):
        """
        关闭处理器，停止后台线程并刷新所有日志
        """
        if not self.running:
            return

        self.running = False
        self.worker_thread.join(timeout=3)


Db_handler = ThreadedDBLogHandler()
Db_handler.setFormatter(logging.Formatter())
Db_handler.setLevel(logging.DEBUG)
Console_handler = logging.StreamHandler()     # 默认输出到 stderr
Console_handler.setLevel(logging.INFO)
Console_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
Db_logger = logging.getLogger("db_logger")
Db_logger.setLevel(logging.DEBUG)
Db_logger.addHandler(Db_handler)
Db_logger.addHandler(Console_handler)

old_int_handler = signal.getsignal(signal.SIGINT)
old_term_handler = signal.getsignal(signal.SIGTERM)
old_up_handler = signal.getsignal(signal.SIGHUP)
def signal_handler(sig, frame):
    # print(
    #     f"\nSignal {sig} received. Flushing logs/msgs and shutting down gracefully..."
    # )
    Db_handler.close()
    if sig == signal.SIGINT:
        signal.signal(signal.SIGINT, old_int_handler)
        os.kill(os.getpid(), signal.SIGINT)
    elif sig == signal.SIGTERM:
        signal.signal(signal.SIGTERM, old_term_handler)
        os.kill(os.getpid(), signal.SIGTERM)
    elif sig == signal.SIGHUP:
        signal.signal(signal.SIGHUP, old_up_handler)
        os.kill(os.getpid(), signal.SIGHUP)


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGHUP, signal_handler)
