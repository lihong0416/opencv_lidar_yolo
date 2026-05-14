from dataclasses import dataclass, field
from typing import Optional

from algl_truck_detect_package.data_objects import TruckAlglResult, TruckDetectResult
from algl_truck_detect_package.utils.common_util import is_valid_algl

from algl_truck_detect_package.data_objects import DetectState


@dataclass(slots=True)
class FieldStabConfig:
    min_conf: float = 0.50
    soft: float = 0.75
    hard: float = 0.97
    k: int = 3


@dataclass(slots=True)
class _FieldStabState:
    current: TruckAlglResult = field(default_factory=TruckAlglResult)
    pending_result: Optional[str] = None
    pending_count: int = 0


class AlglFieldStabilizer:
    """
    规则：
    - new_res 无效/低分：不更新
    - 与 current 同值：confident = max(old,new)，清 pending
    - 与 current 不同：conf >= hard 立即切换；否则 conf >= soft 连续出现 k 帧切换
    - conf 在 [min_conf, soft) 不累计，清 pending
    """

    def __init__(self, cfg: FieldStabConfig | None = None):
        cfg = FieldStabConfig() if cfg is None else cfg
        if cfg.k < 1:
            raise ValueError("k must be >= 1")
        self.cfg = cfg
        self._st = _FieldStabState()

    @property
    def current(self) -> TruckAlglResult:
        return self._st.current

    def reset(self) -> None:
        self._st = _FieldStabState()

    def update(
        self,
        new_res: TruckAlglResult,
        fallback: Optional[TruckAlglResult] = None,
    ) -> TruckAlglResult:
        

        # 过滤无效/低分
        if (not is_valid_algl(new_res)) or (new_res.confident < self.cfg.min_conf):
            # none 回退
            if (
                fallback is not None
                and is_valid_algl(fallback)
            ):
               self._st.current = fallback

            return self._st.current

        cur_res = self._st.current

        # FIXME 如果原来没结果则立刻更新，考虑是否启用？会出现连续计数空结果置空后在有结果后立即更新的场景，对于那种来回波动的场景是否适用？
        if not is_valid_algl(cur_res) and is_valid_algl(new_res):
            self._st.current = new_res
            self._st.pending_result = None
            self._st.pending_count = 0
            return self._st.current

        # 同值：只更新置信度（max），清 pending
        if new_res.result == cur_res.result:
            if new_res.confident > cur_res.confident:
                cur_res.confident = new_res.confident
            self._st.pending_result = None
            self._st.pending_count = 0
            return cur_res

        # 值不同：hard 立即切换
        if new_res.confident >= self.cfg.hard:
            self._st.current = new_res
            self._st.pending_result = None
            self._st.pending_count = 0
            return self._st.current

        # soft：累计连续确认
        if new_res.confident >= self.cfg.soft or new_res.confident >= cur_res.confident:
            if self._st.pending_result == new_res.result:
                self._st.pending_count += 1
            else:
                self._st.pending_result = new_res.result
                self._st.pending_count = 1

            if self._st.pending_count >= self.cfg.k:
                self._st.current = new_res
                self._st.pending_result = None
                self._st.pending_count = 0

            return self._st.current

        # [min_conf, soft)：不累计，清 pending
        self._st.pending_result = None
        self._st.pending_count = 0
        return self._st.current

    def update_with_changed(
        self,
        new_res: TruckAlglResult,
        fallback: Optional[TruckAlglResult] = None,
    ) -> tuple[TruckAlglResult, bool]:
        before = self._st.current.result
        stable = self.update(new_res, fallback)
        after = stable.result
        return stable, (before != after)

# ============================================================
# 2) has_truck 滞回稳定器（进入/退出不同确认帧数）
# ============================================================
@dataclass(slots=True)
class HasTruckConfig:
    k_on: int = 2
    k_off: int = 3


@dataclass(slots=True)
class _HasTruckState:
    stable: bool = False
    on_count: int = 0
    off_count: int = 0


class HasTruckHysteresis:
    """
    - observed=True 连续 k_on 帧 -> stable=True
    - observed=False 连续 k_off 帧 -> stable=False
    """

    def __init__(self, cfg: HasTruckConfig):
        if cfg.k_on < 1 or cfg.k_off < 1:
            raise ValueError("k_on/k_off must be >= 1")
        self.cfg = cfg
        self._st = _HasTruckState()

    def reset(self) -> None:
        self._st = _HasTruckState()

    def update(self, observed: bool) -> bool:
        if observed:
            self._st.on_count += 1
            self._st.off_count = 0
        else:
            self._st.off_count += 1
            self._st.on_count = 0

        if not self._st.stable:
            if self._st.on_count >= self.cfg.k_on:
                self._st.stable = True
                self._st.on_count = 0
                self._st.off_count = 0
        else:
            if self._st.off_count >= self.cfg.k_off:
                self._st.stable = False
                self._st.on_count = 0
                self._st.off_count = 0

        return self._st.stable


# ============================================================
# 4) 融合后（全局）稳定器：has_truck 滞回 + 字段稳定
# ============================================================
@dataclass(slots=True)
class DetectGlobalStabConfig:
    field_cfg: FieldStabConfig = field(default_factory=lambda: FieldStabConfig())
    has_truck_cfg: HasTruckConfig = field(default_factory=lambda: HasTruckConfig())
    region_has_truck_cfg: HasTruckConfig = field(default_factory=lambda: HasTruckConfig())


class DetectResultGlobalStabilizer:
    def __init__(self, cfg: DetectGlobalStabConfig | None = None):
        cfg = DetectGlobalStabConfig() if cfg is None else cfg
        self.cfg = cfg
        self.has_truck_stab = HasTruckHysteresis(cfg.has_truck_cfg)
        self.region_has_truck_stab = HasTruckHysteresis(cfg.region_has_truck_cfg)

        self.dir_stab = AlglFieldStabilizer(cfg.field_cfg)
        self.type_stab = AlglFieldStabilizer(cfg.field_cfg)
        self.load_stab = AlglFieldStabilizer(cfg.field_cfg)
        self.id_stab = AlglFieldStabilizer(cfg.field_cfg)

        self._stable: TruckDetectResult = TruckDetectResult()

    @property
    def current(self) -> TruckDetectResult:
        return self._stable

    def reset(self) -> None:
        # self.has_truck_stab.reset()
        self.reset_algl_field_stabilizer()
        self._stable = TruckDetectResult()

    def reset_algl_field_stabilizer(self) -> None:
        self.dir_stab.reset()
        self.type_stab.reset()
        self.load_stab.reset()
        self.id_stab.reset()        

    def update(self, fused: TruckDetectResult) -> TruckDetectResult:
        if fused.state == DetectState.UNRELIABLE:
            self._stable.state = DetectState.UNRELIABLE
            return self._stable
        
        # 从不可靠转到可靠（刚出盲区）
        # if self._stable.state == DetectState.UNRELIABLE:
        #     self.reset_algl_field_stabilizer()
        
        # 用观测 fused.has_truck 推进滞回，得到稳定 has_truck
        stable_has_truck = self.has_truck_stab.update(fused.has_truck)
        stable_region_has_truck = self.region_has_truck_stab.update(fused.region_has_truck)

        # 稳定无车：直接清空输出
        if not stable_has_truck:
            self.reset()
            self._stable.state = fused.state
            self._stable.has_truck=stable_has_truck
            return self._stable

        # 稳定有车但观测无车：完整沿用历史，仅 state 直通
        if not fused.has_truck:
            self._stable.state = fused.state
            self._stable.has_truck = stable_has_truck
            return self._stable

        # 稳定有车且观测有车：用本帧作为基底隔离外部复用/清空，再覆盖稳定字段
        self._stable = fused
        self._stable.has_truck = stable_has_truck
        self._stable.region_has_truck = stable_region_has_truck
        self._stable.truck_direction = self.dir_stab.update(fused.truck_direction)
        self._stable.truck_type = self.type_stab.update(fused.truck_type)
        self._stable.truck_load_state = self.load_stab.update(fused.truck_load_state)
        self._stable.truck_id = self.id_stab.update(fused.truck_id)

        return self._stable