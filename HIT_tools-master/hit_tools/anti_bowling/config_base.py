"""叠偏检测配置基类 + AST 解析器（直接读源文件，无需安装任何依赖）。

用法：
  将 algl_stack_land_detect_package/configs/XXX.py 直接复制到
  config_tools/anti_bowling/configs/ 目录下，工具会自动解析并加载，
  不会执行 Python 代码，也不需要 algorithms_package 已安装。
"""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ── 本工具自己的配置 dataclass ────────────────────────────────────────────────

@dataclass
class LaserRoiConfig:
    roi_x: Tuple[float, float]
    roi_y: Tuple[float, float]


@dataclass
class LaserTypeConfig:
    roi_group: Dict[float, LaserRoiConfig]
    max_dist: float = 0.01
    min_x_span: float = 0.5


@dataclass
class AntiBowlingConfig:
    """叠偏检测整机配置。"""

    laser_trolley: LaserTypeConfig
    laser_gantry: LaserTypeConfig

    gantry_ids: List[int] = field(default_factory=lambda: [40, 43])
    mirror_ids: List[int] = field(default_factory=lambda: [41, 44])
    treatment_ids: List[int] = field(default_factory=lambda: [40])

    container_height_roi_x: Tuple[float, float] = (0, 4)
    container_height_roi_y: Tuple[float, float] = (-0.5, 0.5)
    container_height_threshold: float = 3.2

    def get_roi(
        self, laser_id: int, container_height: float
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        is_gantry = laser_id in self.gantry_ids
        type_cfg = self.laser_gantry if is_gantry else self.laser_trolley
        if container_height in type_cfg.roi_group:
            roi = type_cfg.roi_group[container_height]
        else:
            closest = min(type_cfg.roi_group.keys(), key=lambda h: abs(h - container_height))
            roi = type_cfg.roi_group[closest]
        return roi.roi_x, roi.roi_y


# ── AST 工具函数 ──────────────────────────────────────────────────────────────

def _ast_to_value(node: ast.expr) -> Any:
    """把 AST 节点转成 Python 基础类型（数字/字符串/元组/列表/字典）。"""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_ast_to_value(node.operand)  # type: ignore[operator]
    if isinstance(node, ast.Tuple):
        return tuple(_ast_to_value(e) for e in node.elts)
    if isinstance(node, ast.List):
        return [_ast_to_value(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {_ast_to_value(k): _ast_to_value(v)
                for k, v in zip(node.keys, node.values) if k is not None}
    # BinOp：仅处理 number * number（角度换算等），这里直接求值
    if isinstance(node, ast.BinOp):
        left = _ast_to_value(node.left)
        right = _ast_to_value(node.right)
        if isinstance(node.op, ast.Mult) and isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return left * right
        if isinstance(node.op, ast.Div) and isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return left / right
        if isinstance(node.op, ast.Add) and isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return left + right
        if isinstance(node.op, ast.Sub) and isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return left - right
    # Attribute（如 np.pi）→ 用 math.pi 兜底
    if isinstance(node, ast.Attribute) and node.attr == "pi":
        import math
        return math.pi
    return None


def _kwargs_from_call(call: ast.Call) -> Dict[str, Any]:
    """提取 Call 节点的所有关键字参数为字典。"""
    return {kw.arg: _ast_to_value(kw.value) for kw in call.keywords if kw.arg}


def _find_calls(tree: ast.AST, name: str) -> List[ast.Call]:
    """在整棵 AST 里找所有调用名为 name 的 Call 节点。"""
    result: List[ast.Call] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            fn_name = (
                func.id if isinstance(func, ast.Name) else
                func.attr if isinstance(func, ast.Attribute) else None
            )
            if fn_name == name:
                result.append(node)
    return result


# ── 主入口：从文件路径解析配置 ───────────────────────────────────────────────

def load_from_file(path: str) -> Optional[AntiBowlingConfig]:
    """
    直接读取 algl_stack_land_detect_package/configs/XXX.py 文件，
    用 AST 解析提取 LASER_GANTRY_CONFIG 和 LASER_TROLLEY_CONFIG，
    返回 AntiBowlingConfig，完全不执行 Python 代码。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8") as f:
        src = f.read()

    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise ValueError(f"配置文件语法错误：{e}") from e

    def _parse_laser_config(call_name: str) -> Optional[LaserTypeConfig]:
        calls = _find_calls(tree, call_name)
        if not calls:
            return None
        kw = _kwargs_from_call(calls[0])

        # ROI_GROUP: {height: StackLandLaserRoiConfig(ROI_X=..., ROI_Y=...)}
        roi_group: Dict[float, LaserRoiConfig] = {}
        roi_group_node = next(
            (kw_node.value for kw_node in calls[0].keywords
             if kw_node.arg == "ROI_GROUP"),
            None,
        )
        if isinstance(roi_group_node, ast.Dict):
            for k_node, v_node in zip(roi_group_node.keys, roi_group_node.values):
                height = _ast_to_value(k_node)  # type: ignore[arg-type]
                if not isinstance(height, (int, float)):
                    continue
                if isinstance(v_node, ast.Call):
                    inner = _kwargs_from_call(v_node)
                    rx = inner.get("ROI_X")
                    ry = inner.get("ROI_Y")
                    if rx and ry:
                        roi_group[float(height)] = LaserRoiConfig(
                            roi_x=tuple(rx[:2]),  # type: ignore[arg-type]
                            roi_y=tuple(ry[:2]),  # type: ignore[arg-type]
                        )

        if not roi_group:
            return None

        return LaserTypeConfig(
            roi_group=roi_group,
            max_dist=float(kw.get("MAX_DIST", 0.01)),
            min_x_span=float(kw.get("MIN_X_SPAN", 0.5)),
        )

    gantry_tc = _parse_laser_config("StackLandLaserConfig")
    # gantry/trolley 都用同一个类名，需要按顺序区分：第 1 个是 gantry，第 2 个是 trolley
    calls = _find_calls(tree, "StackLandLaserConfig")
    if len(calls) < 2:
        return None

    def _parse_laser_call(call: ast.Call) -> Optional[LaserTypeConfig]:
        kw_vals = _kwargs_from_call(call)
        roi_group: Dict[float, LaserRoiConfig] = {}
        roi_group_node = next(
            (kw_node.value for kw_node in call.keywords if kw_node.arg == "ROI_GROUP"),
            None,
        )
        if isinstance(roi_group_node, ast.Dict):
            for k_node, v_node in zip(roi_group_node.keys, roi_group_node.values):
                height = _ast_to_value(k_node)  # type: ignore[arg-type]
                if not isinstance(height, (int, float)):
                    continue
                if isinstance(v_node, ast.Call):
                    inner = _kwargs_from_call(v_node)
                    rx = inner.get("ROI_X")
                    ry = inner.get("ROI_Y")
                    if rx and ry:
                        roi_group[float(height)] = LaserRoiConfig(
                            roi_x=tuple(rx[:2]),  # type: ignore[arg-type]
                            roi_y=tuple(ry[:2]),  # type: ignore[arg-type]
                        )
        if not roi_group:
            return None
        return LaserTypeConfig(
            roi_group=roi_group,
            max_dist=float(kw_vals.get("MAX_DIST", 0.01)),
            min_x_span=float(kw_vals.get("MIN_X_SPAN", 0.5)),
        )

    # 找 LASER_GANTRY_CONFIG 和 LASER_TROLLEY_CONFIG 赋值语句，按变量名区分
    gantry_call: Optional[ast.Call] = None
    trolley_call: Optional[ast.Call] = None

    for node in ast.walk(tree):
        if not isinstance(node, ast.keyword):
            continue
        if node.arg == "LASER_GANTRY_CONFIG" and isinstance(node.value, ast.Call):
            gantry_call = node.value
        elif node.arg == "LASER_TROLLEY_CONFIG" and isinstance(node.value, ast.Call):
            trolley_call = node.value

    if gantry_call is None or trolley_call is None:
        return None

    gantry_tc = _parse_laser_call(gantry_call)
    trolley_tc = _parse_laser_call(trolley_call)
    if gantry_tc is None or trolley_tc is None:
        return None

    # 从 gantry 侧提取箱高检测参数（两侧通常相同）
    gantry_kw = _kwargs_from_call(gantry_call)
    ch_roi_x = gantry_kw.get("CONTAINER_HEIGHT_ROI_X", (0, 4))
    ch_roi_y = gantry_kw.get("CONTAINER_HEIGHT_ROI_Y", (-0.5, 0.5))
    ch_threshold = float(gantry_kw.get("CONTAINER_HEIGHT_THRESHOLD", 3.2))

    return AntiBowlingConfig(
        laser_gantry=gantry_tc,
        laser_trolley=trolley_tc,
        container_height_roi_x=tuple(ch_roi_x),  # type: ignore[arg-type]
        container_height_roi_y=tuple(ch_roi_y),  # type: ignore[arg-type]
        container_height_threshold=ch_threshold,
    )
