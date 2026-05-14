import traceback
from typing import Any
import numpy as np
import ctypes
import warnings
from multiprocessing import shared_memory, Array


class AutoCloseSharedMemory:
    """包装 shared_memory.SharedMemory，在 close() 时自动释放缓冲。"""

    def __init__(self, shm: shared_memory.SharedMemory, pool, idx: int, frame_id: int):
        self._shm = shm
        self._pool = pool
        self._idx = idx
        self._frame_id = frame_id
        self._closed = False

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._shm.close()
            except FileNotFoundError:
                pass
            self._pool._release_idx(self._idx, self._frame_id)

    def __getattr__(self, name):
        return getattr(self._shm, name)

    def __del__(self):
        try:
            if not self._closed:
                self.close()
        except Exception:
            pass


class SharedMemoryPool:
    """宽松双缓冲共享内存池（64 位帧计数 + 自动释放 + 稳定）"""

    def __init__(self, name_prefix: str, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.frame_bytes = int(np.prod(shape) * self.dtype.itemsize)
        self.name_prefix = name_prefix
    
        # 创建两个共享缓冲区域
        self.shms = [
            shared_memory.SharedMemory(create=True, size=self.frame_bytes, name=f"{name_prefix}_{i}") for i in range(2)
        ]

        # 状态管理：0=写中, 1=可读, 2=正在读
        self.state = Array("b", [1, 1], lock=True)
        self.latest_index = Array("i", [-1], lock=True)
        self.write_index = 0
        self._closed = False

        # 帧计数（64位，全局单调）
        self.frame_counter = Array(ctypes.c_ulonglong, [0], lock=True)
        # 最近一次“成功交付”的帧 id（用于外部视角的“最新已处理到哪”）
        self.last_read_counter = Array(ctypes.c_ulonglong, [0], lock=True)
        # pool 内部去重：同一 frame_id 只交付一次
        self.last_delivered_counter = Array(ctypes.c_ulonglong, [0], lock=True)

    def write_frame(self, frame: np.ndarray):
        """永不等待，优先覆盖未被读的缓冲。"""
        with self.state.get_lock():
            s0, s1 = self.state[:]
            if s0 != 2:
                i = 0
            elif s1 != 2:
                i = 1
            else:
                i = self.write_index  # 理论上不会两块都在读
            self.state[i] = 0  # 正在写

        shm = self.shms[i]
        np.copyto(np.ndarray(self.shape, dtype=self.dtype, buffer=shm.buf), frame)

        with self.latest_index.get_lock():
            self.latest_index[0] = i

        # 写完数据后再 ++，保证每个 id 对应“已写完的一帧”
        with self.frame_counter.get_lock():
            self.frame_counter[0] += 1  # 自增64位计数器

        with self.state.get_lock():
            self.state[i] = 1  # 写完可读

        self.write_index = i

    def get_latest_frame(self) -> tuple[None, None] | tuple[np.ndarray[Any, Any], AutoCloseSharedMemory]:
        """
        仅当有新帧且未重复时返回最新图像，否则返回 None。

        调整点：
        - 先根据 latest_index + state 自旋，确认本轮“确实能读到一块 buffer”；
        - 抢到读权限后，再读取 frame_counter，并用 last_* 计数做去重。
        这样：只要自旋本来能拿到这帧，就不会被计数逻辑提前判掉，减少“无意义丢帧”。
        """

        # 1. 先根据 latest_index 找到当前候选 buffer
        idx = self.latest_index[0]
        if idx < 0:
            return None, None

        # 2. 对这块 buffer 自旋等待其变为可读（state == 1），再抢成 2
        MAX_SPIN = 10
        import time

        for _ in range(MAX_SPIN):
            with self.state.get_lock():
                state = self.state[idx]
                if state == 1:
                    # 可读，抢占为正在读
                    self.state[idx] = 2
                    break
                elif state == 2:
                    # 正在被其它消费者读，本次就放弃，避免重复读
                    return None, None
                # state == 0：正在写，稍微等一下
            time.sleep(0.0001)
        else:
            # 自旋多次仍未等到可读，本次就放弃（不动计数器，后续还有机会再试）
            return None, None

        # 3. 走到这里，说明这块 buffer 的内容本轮“确实能被读到”
        #    现在再读取当前最新的 frame_id
        with self.frame_counter.get_lock():
            current_id = self.frame_counter[0]

        # 4. pool 内去重：同一个 frame_id 只真正交付一次
        with self.last_delivered_counter.get_lock():
            if current_id == self.last_delivered_counter[0]:
                # 这帧已经交付过，本轮是重复暴露，恢复状态后返回 None
                with self.state.get_lock():
                    if self.state[idx] == 2:
                        self.state[idx] = 1
                return None, None

            # 标记这次准备交付 current_id，对应“最新帧”
            self.last_delivered_counter[0] = current_id

        # 5. 确认到这里：本轮将真正交付一个“新的” frame_id
        #    再更新 last_read_counter，表示外部视角的“已经处理到哪一帧”
        with self.last_read_counter.get_lock():
            if self.last_read_counter[0] < current_id:
                self.last_read_counter[0] = current_id

        # 6. attach 并返回 numpy 视图 + 自动释放包装
        shm = shared_memory.SharedMemory(name=f"{self.name_prefix}_{idx}")
        arr = np.ndarray(self.shape, dtype=self.dtype, buffer=shm.buf)
        return arr, AutoCloseSharedMemory(shm, self, idx, current_id)

    # --------------------------------------------------
    def _release_idx(self, idx: int, frame_id: int):
        """消费者关闭时释放缓冲块"""
        with self.state.get_lock():
            # 校验防止误释放当前写块
            if self.state[idx] == 2:
                self.state[idx] = 1

    def close(self):
        """释放共享内存（仅创建者调用）"""
        if self._closed:
            return
        self._closed = True
        for shm in self.shms:
            try:
                shm.close()
                shm.unlink()
            except FileNotFoundError:
                pass
            except Exception as e:
                warnings.warn(f"SharedMemory close warning: {e}", RuntimeWarning)


def cleanup_stale_shm(prefix_list: list[str], shm_dir: str = "/dev/shm"):
    """
    启动前清理可能残留的共享内存段。
    通过前缀匹配删除，例如: ["truck_", "car_num_"]。

    仅适用于明确知道这些前缀只由本项目使用的场景。
    """
    import os
    from multiprocessing import shared_memory

    try:
        names = os.listdir(shm_dir)
    except FileNotFoundError:
        # 非 Linux or 没有 /dev/shm
        return
    except Exception:
        traceback.print_exc()
        return

    for name in names:
        # 只清理匹配前缀的对象
        if not any(name.startswith(prefix) for prefix in prefix_list):
            continue

        try:
            shm = shared_memory.SharedMemory(name=name, create=False)
        except FileNotFoundError:
            # 在我们 attach 前就被系统/别的进程删掉了
            continue
        except Exception as e:
            print(f"[Cleanup] Failed attach shm {name}: {e}")
            continue

        try:
            shm.close()
            shm.unlink()
            print(f"[Cleanup] Removed orphan shm: {name}")
        except FileNotFoundError:
            # 已经被别的地方删了
            pass
        except Exception as e:
            print(f"[Cleanup] Failed unlink {name}: {e}")
