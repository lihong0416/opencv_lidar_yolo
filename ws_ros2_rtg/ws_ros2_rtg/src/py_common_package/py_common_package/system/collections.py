from threading import Lock
from typing import Generic, Optional, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class ThreadSafeDict(Generic[K, V]):
    def __init__(self, init_dict: Optional[dict[K, V]] = None):
        self.data: dict[K, V] = init_dict.copy() if init_dict else {}
        self.lock = Lock()  # 创建锁

    def set(self, key: K, value: V) -> None:
        with self.lock:  # 确保对字典的写操作是线程安全的
            self.data[key] = value

    def get(self, key: K) -> Optional[V]:
        with self.lock:  # 确保对字典的读操作是线程安全的
            return self.data.get(key)

    def remove(self, key: K) -> None:
        with self.lock:
            if key in self.data:
                del self.data[key]

    def items(self) -> list[tuple[K, V]]:
        with self.lock:
            return list(self.data.items())  # 返回一个浅拷贝

    def __contains__(self, key: K) -> bool:
        with self.lock:
            return key in self.data

    def keys(self) -> list[K]:
        with self.lock:
            return list(self.data.keys())

    def values(self) -> list[V]:
        with self.lock:
            return list(self.data.values())

    def __len__(self) -> int:
        with self.lock:
            return len(self.data)
        
    def clear(self) -> None:
        with self.lock:
            self.data.clear()