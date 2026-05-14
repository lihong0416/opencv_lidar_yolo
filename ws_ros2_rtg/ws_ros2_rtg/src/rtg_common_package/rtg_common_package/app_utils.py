import itertools
from multiprocessing import Process, Queue
from typing import Callable, Dict, Iterable, List, Optional
from py_common_package.shared_memory_pool import SharedMemoryPool
import numpy as np

import rclpy
from rclpy.node import Node
from rtg_common_package.base.process_base import AlglProcessContext


def create_io_dicts(
    name_prefix: str,
    ids: Iterable[str],
    shapes: dict[str, tuple[int, int, int]],
    dtype=np.uint8,
    queue_maxsize: int = 1,
    use_shm: bool = True,
) -> tuple[Dict[str, Queue], Dict[str, Queue], Dict[str, Optional[SharedMemoryPool]]]:
    """
    返回: (input_queues, output_queues, shm_pools)
    可直接喂给 AlglProcessContext / AlglProcessIOHelper
    """
    input_queues: dict[str, Queue] = {id: Queue(maxsize=queue_maxsize) for id in ids}
    output_queues: dict[str, Queue] = {id: Queue(maxsize=queue_maxsize) for id in ids}
    if use_shm:
        shm_pools: dict[str, Optional[SharedMemoryPool]] = {id: SharedMemoryPool(f"{name_prefix}_{id}", shapes[id], dtype) for id in ids}
    else:
        shm_pools: dict[str, Optional[SharedMemoryPool]] = {id: None for id in ids}
    return input_queues, output_queues, shm_pools


def start_processes_from_contexts(
    context_factory: Callable[[str], AlglProcessContext],
    process_factory: Callable[[AlglProcessContext], Process],
    ids: Iterable[str],
) -> List[Process]:
    """
    传入：如何根据 id 生成 context、如何根据 context 生成 Process，以及一组 id。
    输出：启动好的 Process 列表。
    """
    processes: List[Process] = []
    for pid in ids:
        ctx = context_factory(pid)
        p = process_factory(ctx)
        p.start()
        processes.append(p)
    return processes


def cleanup_queues(queue_dicts: Iterable[Dict[str, Queue]]) -> None:
    try:
        for q in itertools.chain.from_iterable(d.values() for d in queue_dicts):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass
        print("[cleanup] 队列已关闭")
    except Exception as e:
        print(f"[cleanup] 队列清理错误: {e}")


def cleanup_shm_pools(shm_dicts: Iterable[Dict[str, Optional[SharedMemoryPool]]]) -> None:
    try:
        for shm_dict in shm_dicts:
            for shm_pool in shm_dict.values():
                try:
                    if shm_pool is not None:
                        shm_pool.close()
                except Exception:
                    pass
        print("[cleanup] 共享内存已释放")
    except Exception as e:
        print(f"[cleanup] 共享内存清理出错: {e}")


def cleanup_processes(processes: Iterable[Process]) -> None:
    try:
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join(timeout=3.0)
        print("[cleanup] 所有进程已退出")
    except Exception as e:
        print(f"[cleanup] 进程清理时出错: {e}")


def cleanup_ros_node_and_shutdown(ros_node: Node) -> None:
    try:
        if ros_node is not None:
            ros_node.destroy_node()
            print("[cleanup] ROS 节点已销毁")
    except Exception as e:
        print(f"[cleanup] 节点销毁异常: {e}")

    try:
        if rclpy.ok():
            rclpy.shutdown()
            print("[cleanup] ROS 已关闭")
    except Exception as e:
        print(f"[cleanup] ROS shutdown 异常: {e}")
