from abc import ABC
from typing import Any


class Singleton(type):
    def __init__(self, *args, **kwargs) -> None:
        self.__instance = None
        super().__init__(*args, **kwargs)

    def __call__(self, *args, **kwargs) -> Any:
        if self.__instance is None:
            self.__instance = super(Singleton, self).__call__(*args, **kwargs)
        return self.__instance


class SingletonABCMeta(ABC):
    """将抽象基类元类 (ABCMeta) 和 单例结合到一起的元类 带参数的构造函数只有第一次的参数会生效"""

    _instances = {}

    def __call__(cls, *args, **kwargs):
        # 单例逻辑
        if cls not in cls._instances:
            instance = super().__call__(*args, **kwargs)
            cls._instances[cls] = instance
        return cls._instances[cls]
