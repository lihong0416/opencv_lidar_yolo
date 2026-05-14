from enum import Enum

from narwhals import Unknown

# 人员检测结果枚举类
class PersonDetectStatus(Enum):
    UNKNOW = 1
    STATIC = 2
    INTERNAL = 3

# 相机类型枚举类，视角
class CameraViewType(Enum):
    OVERHEAD = 1
    SIDEVIEW = 2