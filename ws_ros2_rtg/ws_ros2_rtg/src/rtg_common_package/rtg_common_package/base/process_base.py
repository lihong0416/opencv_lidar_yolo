from abc import ABC, abstractmethod
from dataclasses import dataclass
from multiprocessing import Process, Queue
import threading
from typing import Generic, Optional, TypeVar
import traceback
from algorithms_package.configs.algl_config_base import AlglConfigBase
import numpy as np
from py_common_package.utils.multi_process_util import put_queue_data

from py_common_package.shared_memory_pool import SharedMemoryPool


TInput = TypeVar("TInput")
TOutput = TypeVar("TOutput")
TConfig = TypeVar("TConfig", bound=AlglConfigBase)


@dataclass(slots=True)
class AlglProcessTask(Generic[TInput]):
    """
    通用任务类型，既可用于普通传输（payload），
    也可用于共享内存方式的任务（use_shm=True）。
    """

    use_shm: bool
    # 普通任务数据
    payload: TInput
    frame: Optional[np.ndarray] = None
    context: Optional[dict] = None
    # 共享内存任务信息
    shape: Optional[tuple[int, ...]] = None
    dtype: Optional[str] = None


class AlglProcessIOHelper(Generic[TInput]):
    """
    主进程 I/O 辅助类。
    负责：
      - 从固定池申请空闲块；
      - 写入帧数据；
      - 向子进程队列提交任务；
    """

    def __init__(self, input_queues: dict[str, Queue], shm_pools: dict[str, Optional[SharedMemoryPool]]):
        self.input_queues: dict[str, Queue] = input_queues
        self.shm_pools: dict[str, Optional[SharedMemoryPool]] = shm_pools

    def put_input(
        self,
        frame: Optional[np.ndarray],
        payload: TInput,
        id: str,
        context: Optional[dict] = None,
    ):
        """
        将帧写入共享内存池并放入对应队列。
        """

        if frame is None:
            task = AlglProcessTask(
                use_shm=False,
                context=context,
                payload=payload,
            )

        else:
            pool = self.shm_pools[id]
            use_shm = pool is not None

            task: AlglProcessTask[TInput] = AlglProcessTask(
                use_shm=use_shm,
                context=context,
                payload=payload,
                shape=frame.shape,
                dtype=str(frame.dtype),
            )

            if use_shm:
                pool.write_frame(frame)
            else:
                task.frame = frame

        put_queue_data(self.input_queues[id], task)
        # try:
        #     self.input_queues[id].put_nowait(task)
        # except:
        #     pass


@dataclass(slots=True)
class AlglProcessContext:
    input_queue_dict: dict[str, Queue]
    output_queue_dict: dict[str, Queue]
    shm_pools: dict[str, Optional[SharedMemoryPool]]
    process_id: str


class AlglProcessBase(Process, Generic[TInput, TOutput], ABC):
    """
    并发版 AlglProcessBase：
    - 一个队列固定一条线程处理
    - 子类只需实现 load_model() 和 do_run(data)
    """

    def __init__(self, context: AlglProcessContext):
        super().__init__(daemon=True)
        self.input_queue_dict: dict[str, Queue] = context.input_queue_dict
        self.output_queue_dict: dict[str, Queue] = context.output_queue_dict
        self.shm_pools: dict[str, Optional[SharedMemoryPool]] = context.shm_pools
        self.process_id: str = context.process_id

    @abstractmethod
    def load_model(self):
        raise NotImplementedError

    @abstractmethod
    def do_run(self, data: TInput, frame: Optional[np.ndarray], context: Optional[dict], id: str) -> Optional[TOutput]:
        raise NotImplementedError

    def _process_one(self, id: str, task: AlglProcessTask[TInput]):
        """单个任务单独执行线程"""
        frame = task.frame
        shm = None
        if task.use_shm:
            # Attach 同名共享内存从池中获取
            pool = self.shm_pools[id]
            if pool is not None:
                try:
                    frame, shm = pool.get_latest_frame()
                except Exception:
                    traceback.print_exc()
                    print(f"[Worker-{self.process_id}] Failed to attach shared memory for {id}")
                    return

        try:
            output = self.do_run(data=task.payload, frame=frame, context=task.context, id=id)
            if output is not None:
                out_queue = self.output_queue_dict.get(id)
                if out_queue is not None:
                    put_queue_data(out_queue, output)
        except Exception as e:
            traceback.print_exc()
            print(f"[Worker-{self.process_id}] Error on queue {id}: {e}")
        finally:
            if task.use_shm:
                if shm is not None:
                    try:
                        shm.close()
                    except Exception:
                        traceback.print_exc()

    def _queue_worker_loop(self, qid: str, q: Queue):
        print(f"[Worker-{self.process_id}] queue {qid} worker started")
        while True:
            try:
                task = q.get()  # 阻塞等待该路任务
            except (EOFError, OSError):
                # 主进程关闭了队列 / 管道断开，认为是退出信号
                print(f"[Worker-{self.process_id}] queue {qid} detected EOF, exiting worker thread.")
                break
            except Exception as e:
                print(f"[Worker-{self.process_id}] queue {qid} get() error: {e!r}, exiting worker.")
                break

            if task is None:
                print(f"[Worker-{self.process_id}] queue {qid} got poison pill(None), exiting.")
                break

            try:
                self._process_one(qid, task)
            except Exception:
                traceback.print_exc()
        print(f"[Worker-{self.process_id}] queue {qid} worker stopped")

    def run(self):
        # p = psutil.Process()
        # p.cpu_affinity(list(range(64, 128)))
        try:
            print(f"[Worker-{self.process_id}] Loading model...")
            self.load_model()
            print(f"[Worker-{self.process_id}] Model loaded; starting per-queue workers")

            threads = []

            for qid, q in self.input_queue_dict.items():
                t = threading.Thread(
                    target=self._queue_worker_loop,
                    args=(qid, q),
                    daemon=True,
                    name=f"worker-{self.process_id}-q{qid}",
                )
                t.start()
                threads.append(t)

            for t in threads:
                t.join()

            print(f"[Worker-{self.process_id}] All queue workers exited, process will exit.")

        except KeyboardInterrupt:
            # 一般 Ctrl+C 在主进程，不会直接打到子进程这里，
            print(f"[Worker-{self.process_id}] KeyboardInterrupt, exiting.")


class AlglProcessBaseWithConfig(AlglProcessBase[TInput, TOutput], Generic[TInput, TOutput, TConfig]):
    def __init__(self, context: AlglProcessContext, config: TConfig):
        super().__init__(context)
        self.config = config
