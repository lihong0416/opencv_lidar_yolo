from dataclasses import dataclass, field, fields
import enum
import time
from typing import Any, Callable, Optional, ClassVar
import numpy as np
from algorithms_package.algl_utils.ImageProcess import ImageProcess
from rtg_algorithm_interfaces.msg import GuidTask
from sensor_device_interfaces.msg import PlcMsg


class GuidState(enum.IntEnum):
    """引导状态，0=未引导 1=引导中 2=引导到位 3=故障"""

    UNGUID = 0
    GUIDING = 1
    GUID_POSITION = 2
    GUID_ERR = 3


class DetectState(enum.IntEnum):
    RELIABLE = 0
    UNRELIABLE = 1


class TruckLoadState(str, enum.Enum):
    """
    集装箱位置编码说明：
    000=无箱 100=前20尺 001=后20尺 010=中20尺 111=大箱40尺 121=大箱45尺 101=双箱
    """

    NONE = "none"
    """无法判断"""

    EMPTY = "000"
    """无箱"""

    FRONT_20 = "100"
    """前20尺"""

    REAR_20 = "001"
    """后20尺"""

    MIDDLE_20 = "010"
    """中20尺"""

    LARGE_40 = "111"
    """大箱40尺"""

    LARGE_45 = "121"
    """大箱45尺"""

    DOUBLE_20 = "101"
    """双箱"""


@dataclass(slots=True)
class ImageInfo:
    image_path: str = ""
    datetime: int = field(default_factory=lambda: int(1000 * time.time()))


@dataclass(slots=True)
class TruckAlglResult:
    state: int = 0
    confident: float = 0.0
    result: str = "none"
    image: ImageInfo = field(default_factory=ImageInfo)


@dataclass(slots=True)
class TruckCarNumInput:
    task: str
    polygon: np.ndarray
    p1p2: tuple[int, int, int, int]


@dataclass(slots=True)
class TruckCarNumOutput:
    result: TruckAlglResult


@dataclass(slots=True)
class ContainerPos:
    container_x: float = 0.0
    container_y: float = 0.0
    container_z: float = 0.0
    container_t: float = 0.0
    container_size: int = 0


# 反馈集卡识别 / 集卡引导 / 集卡
@dataclass(slots=True)
class TruckDetectResult:
    has_truck: bool = False  # 是否有集卡
    region_has_truck: bool = False  # 检测区域内是否有集卡
    anti_truck_cabin_smash: int = 0  # 车头防砸 0无 / 1有
    tracking_id: str = "0"
    truck_head_conf: float = 0.0
    lane_id: str = "00"  # 车道号
    truck_x: float = 0.0  # 集卡目标位置
    truck_y: float = 0.0
    truck_z: float = 0.0
    truck_t: float = 0.0
    truck_direction: TruckAlglResult = field(default_factory=TruckAlglResult)  # 集卡朝向
    container_count: int = 0  # 集装箱数量
    container_pos: dict[str, ContainerPos] = field(
        default_factory=lambda: {"cntr1": ContainerPos(), "cntr2": ContainerPos()}
    )  # 集装箱位置
    container_gap: float = 0.0  # 集装箱间距
    container_height_not_equal: bool = False  # 双箱高度
    truck_load_state: TruckAlglResult = field(default_factory=TruckAlglResult)  # 带箱状态
    truck_type: TruckAlglResult = field(default_factory=TruckAlglResult)  # 集卡类型
    truck_id: TruckAlglResult = field(default_factory=TruckAlglResult)  # 车牌号识别结果
    state: DetectState = DetectState.RELIABLE

    def to_pretty_str(self) -> str:
        def bool01(v: bool) -> int:
            return 1 if v else 0

        lines: list[str] = []

        lines.append("TruckDetectResult {")

        # basic status
        lines.append("  Basic:")
        lines.append(f"    has_truck             : {bool01(self.has_truck)}")
        lines.append(f"    region_has_truck      : {bool01(self.region_has_truck)}")
        lines.append(f"    lane_id               : {self.lane_id}")
        lines.append(f"    state                 : {self.state.name} ({self.state.value})")

        # safety / abnormal state
        lines.append("  Safety & Position:")
        lines.append(f"    anti_cabin_smash(0/1) : {self.anti_truck_cabin_smash}")
        lines.append(f"    truck_head_conf       : {self.truck_head_conf:.3f}")

        # pose / location
        lines.append("  Pose & Location:")
        lines.append(f"    truck_x               : {self.truck_x:.3f}")
        lines.append(f"    truck_y               : {self.truck_y:.3f}")
        lines.append(f"    truck_z               : {self.truck_z:.3f}")
        lines.append(f"    truck_t               : {self.truck_t:.3f}")
        lines.append(f"    truck_direction       : {self.truck_direction.result}, {self.truck_direction.confident:.3f}")

        # containers
        lines.append("  Containers:")
        lines.append(f"    count                 : {self.container_count}")
        lines.append(f"    gap                   : {self.container_gap:.3f}")
        lines.append(f"    height_not_equal      : {bool01(self.container_height_not_equal)}")
        lines.append("    positions:")
        for key, pos in self.container_pos.items():
            lines.append(f"      - {key}: {pos}")

        # algorithmic results
        lines.append("  Algo Results:")
        lines.append(f"    load_state            : {self.truck_load_state.result}, {self.truck_load_state.confident:.3f}")
        lines.append(f"    truck_type            : {self.truck_type.result}, {self.truck_type.confident:.3f}")
        lines.append(f"    truck_id              : {self.truck_id.result}, {self.truck_id.confident:.3f}")

        lines.append("}")
        return "\n".join(lines)

    def __str__(self) -> str:
        """
        print(result) 时默认用美化后的格式。
        """
        return self.to_pretty_str()


@dataclass(slots=True)
class TruckModelResult:
    score: float = 0.0
    p1p2: tuple[int, int, int, int] = field(default_factory=tuple)
    xywh: tuple[int, int, int, int] = field(default_factory=tuple)


@dataclass(slots=True)
class TruckPartPosition:
    car: TruckModelResult = field(default_factory=TruckModelResult)
    _20_cntr: list[TruckModelResult] = field(default_factory=list)
    car_board: list[TruckModelResult] = field(default_factory=list)
    car_front: list[TruckModelResult] = field(default_factory=list)
    forerunner: list[TruckModelResult] = field(default_factory=list)
    front_locks: list[TruckModelResult] = field(default_factory=list)
    huge_cntr: list[TruckModelResult] = field(default_factory=list)
    locks: list[TruckModelResult] = field(default_factory=list)
    outside_car_board: list[TruckModelResult] = field(default_factory=list)
    outside_locks: list[TruckModelResult] = field(default_factory=list)
    rear_locks: list[TruckModelResult] = field(default_factory=list)
    lock_button: list[TruckModelResult] = field(default_factory=list)
    f_container: Optional[TruckModelResult] = None
    r_container: Optional[TruckModelResult] = None

    LIST_FIELDS: ClassVar[list[str]] = [
        "_20_cntr",
        "car_board",
        "car_front",
        "forerunner",
        "front_locks",
        "huge_cntr",
        "locks",
        "outside_car_board",
        "outside_locks",
        "rear_locks",
        "lock_button",
    ]

    SINGLE_FIELDS: ClassVar[list[str]] = [
        "car",
        "f_container",
        "r_container",
    ]

    def has_any_part(self) -> bool:
        """检查当前实例是否存在任意一个非空列表字段（car 不算）"""
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, list) and value:  # 非空列表为 True
                return True
        return False

    @property
    def car_score(self) -> float:
        return self.car.score

    @property
    def car_front_score(self) -> float:
        return self.car_front[0].score if self.car_front else 0.0

    @property
    def huge_cntr_width(self) -> int:
        return self.huge_cntr[0].xywh[2]

    @property
    def huge_cntr_x(self) -> int:
        return self.huge_cntr[0].xywh[0]

    @property
    def car_front_x(self) -> int:
        return self.car_front[0].xywh[0]

    @property
    def car_board_x(self) -> int:
        return self.car_board[0].xywh[0] if self.car_board else self.outside_car_board[0].xywh[0]

    @property
    def car_board_score(self) -> float:
        return self.car_board[0].score if self.car_board else self.outside_car_board[0].score

    @property
    def _20_cntr_1st_x(self) -> int:
        return self._20_cntr[0].xywh[0]

    @property
    def _20_cntr_2rd_x(self) -> int:
        return self._20_cntr[1].xywh[0]

    @property
    def itk_car_board_1st_x(self) -> int:
        return self.car_board[0].xywh[0]

    @property
    def itk_car_board_2rd_x(self) -> int:
        return self.car_board[1].xywh[0]

    @property
    def otk_car_board_1st_x(self) -> int:
        return self.outside_car_board[0].xywh[0]

    @property
    def otk_car_board_2rd_x(self) -> int:
        return self.outside_car_board[1].xywh[0]


@dataclass(slots=True)
class TruckGuidPosResult:
    car_list: list[TruckPartPosition] = field(default_factory=list)
    others: TruckPartPosition = field(default_factory=TruckPartPosition)
    _primary_idx: int | None = None

    @classmethod
    def create(
        cls,
        obj_lst: list[tuple[Any, str, float, Any, tuple[int, int, int, int]]],
        detect_polygon: np.ndarray,
        image_process: ImageProcess,
        select_primary_idx: Callable[[list[TruckPartPosition]], Optional[int]],
        car_polygon_margins: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> "TruckGuidPosResult":
        """
        根据 obj_lst 创建 TruckGuidPosResult:
        - 把 class_name == "car" 的目标作为车，生成 car_list
        - 其他目标根据是否落在车 polygon 内，挂到对应的 car_pos 上
        - 不修改传入的 obj_lst

        car_board:车板, rear_locks:后导板, forerunner:前导板, locks:内集卡车板中间导板
        front_locks:前导板, car_front:车头, 20_cntr:20尺箱子, huge_cntr:40/45尺箱,
        car:整车, outside_car_board:外集卡车板, outside_locks:外集卡锁头, lock_button:集装箱箱角
        """
        guid_pos = cls()

        car_candidates: list[tuple[Any, str, float, Any, tuple[int, int, int, int]]] = []
        non_car_objs: list[tuple[Any, str, float, Any, tuple[int, int, int, int]]] = []

        for obj in obj_lst:
            class_id, class_name, score, p1p2, xywh = obj
            if class_name == "car":
                car_candidates.append(obj)
            else:
                non_car_objs.append(obj)

        # 1. 找出所有 car，并创建对应的 TruckPartPosition
        for car in car_candidates:
            class_id, _, score, p1p2, xywh = car

            # 只有在检测区域才记录
            if image_process.is_point_in_mask((xywh[0], xywh[1]), detect_polygon):
                model_res = TruckModelResult(score=score, p1p2=p1p2, xywh=xywh)
                guid_pos.car_list.append(TruckPartPosition(car=model_res))

        # 2. 如果没有car, car_front, huge_cntr, 20_cntr但是有car_board或outside_car_board，则尝试补救
        if not guid_pos.car_list:
            has_car_front = any(obj[1] == "car_front" for obj in obj_lst)
            has_huge_cntr = any(obj[1] == "huge_cntr" for obj in obj_lst)
            has_20_cntr = any(obj[1] == "20_cntr" for obj in obj_lst)
            has_car_board = any(obj[1] == "car_board" for obj in obj_lst)
            has_outside_car_board = any(obj[1] == "outside_car_board" for obj in obj_lst)

            if not (has_car_front or has_huge_cntr or has_20_cntr) and (has_car_board or has_outside_car_board):
                # 尝试用 car_board 或 outside_car_board 来补救生成一个 car_pos
                for class_id, class_name, score, p1p2, xywh in obj_lst:
                    if class_name in ("car_board", "outside_car_board"):
                        if image_process.is_point_in_mask((xywh[0], xywh[1]), detect_polygon):
                            model_res = TruckModelResult(score=score, p1p2=p1p2, xywh=xywh)
                            guid_pos.car_list.append(TruckPartPosition(car=model_res))
                            break  # 只补救一个 car_pos

        # 3. 初始化“当前未被任何 car 命中的目标”（不改动原始 obj_lst）
        remaining_objs = non_car_objs

        # 4. 依次处理每个 car_pos，命中一次就从 remaining_objs 中剔除
        for car_pos in guid_pos.car_list:
            car_polygon = image_process.xywh_to_mask_points(car_pos.car.xywh, car_polygon_margins)
            new_remaining = []

            for class_id, class_name, score, p1p2, oxywh in remaining_objs:
                x1, y1, w, h = oxywh

                if image_process.is_point_in_mask((x1, y1), car_polygon):
                    # 命中：挂到当前 car_pos 对应的属性上
                    param_str = "_20_cntr" if class_name == "20_cntr" else class_name
                    param: list[TruckModelResult] = getattr(car_pos, param_str)
                    param.append(TruckModelResult(score, p1p2, oxywh))
                else:
                    # 未命中：继续留给后续的 car_pos
                    new_remaining.append((class_id, class_name, score, p1p2, oxywh))

            remaining_objs = new_remaining

        # 5. 零碎部件
        for class_id, class_name, score, p1p2, oxywh in remaining_objs:
            if image_process.is_point_in_mask((oxywh[0], oxywh[1]), detect_polygon):
                param_str = "_20_cntr" if class_name == "20_cntr" else class_name
                param: list[TruckModelResult] = getattr(guid_pos.others, param_str)
                param.append(TruckModelResult(score, p1p2, oxywh))

        # 6. 过滤非集卡
        guid_pos._filter_truck()
        guid_pos._primary_idx = select_primary_idx(guid_pos.car_list)

        # 不改动 obj_lst，只返回构建好的 guid_pos
        return guid_pos

    def _filter_truck(self):
        self.car_list = [car_pos for car_pos in self.car_list if car_pos.has_any_part()]

    def get_primary_part_position(self) -> TruckPartPosition | None:
        if self.car_list and self._primary_idx is not None:
            return self.car_list[self._primary_idx]
        return None


@dataclass(slots=True)
class TruckGuidResult:
    guid_state: GuidState = GuidState.UNGUID  # 引导状态
    truck_distance: float = 0.0  # 集卡距离（单位：米）
    car_target_y: float = 0.0  # 目标y坐标（或纵向偏移）
    truck_move_direction: int = 0  # 移动方向
    guid_center: list = field(default_factory=list)  # 引导中心点坐标
    standard_center: list = field(default_factory=list)  # 标准参考中心点
    is_on_position: bool = False  # 是否到位
    state: DetectState = DetectState.RELIABLE

    def set_err(self):
        self.guid_state = GuidState.GUID_ERR
        self.guid_center = [0, 0]
        self.standard_center = [0, 0]
        self.is_on_position = False
        self.car_target_y = 0.0
        self.truck_distance = 0.0
        self.truck_move_direction = 0


@dataclass(slots=True)
class TruckDetectInput:
    guid_task: Optional[GuidTask]  # 引导任务信息
    plc_info: PlcMsg
    last_direction: Optional[TruckAlglResult] = None
    last_load_state: Optional[TruckAlglResult] = None
    last_truck_type: Optional[TruckAlglResult] = None


@dataclass(slots=True)
class TruckDetectOutput:
    det_res: TruckDetectResult
    guid_res: TruckGuidResult
