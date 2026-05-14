import copy
from re import S
import re
import traceback

from algorithms_package.configs.algl_config_base import AlglStackScanConfig

from algorithms_package.configs.algl_config_base import StackScanSensorConfig
from rtg_algorithm_interfaces.msg import SlotScanMsg
from rtg_common_package.lidar_utils import pc2_to_ndarray
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeWithExceptionReporter
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
import rclpy
from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg import CameraMsg
from rtg_algorithm_interfaces.msg import BayScanMsg
from rtg_algorithm_interfaces.msg import SlotScanMsg
from rtg_algorithm_interfaces.msg import GantryPosMsg
from rtg_algorithm_interfaces.msg import ExecStatusMsg
from rtg_algorithm_interfaces.msg import ResetScanRes

from rclpy.publisher import Publisher
import time
from datetime import datetime
from sensor_msgs.msg import Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
import numpy as np
from std_msgs.msg import Header
from rtg_common_package.base.camera_base import FrameStruct
from rclpy.qos import qos_profile_sensor_data
from rtg_algorithm_interfaces.msg import DataSyncMsg
from .stack_scan_service import StackScanService
from typing import Dict
import logging
import os
from pathlib import Path  # 导入 Path
from logging.handlers import TimedRotatingFileHandler
import builtins
import numpy as np
from cv_bridge import CvBridge
from rtg_common_package.ros_utils import init_msg_subscriber, init_msg_publisher

# 设计业务逻辑日志拦截器 (确保 print 输出也进入业务日志文件)
# 使用 TimedRotatingFileHandler 实现每天自动按日期切割日志
_BUSINESS_LOG_PATH = os.environ.get("STACK_SCAN_BUSINESS_LOG", "/home/dnt/ws_ros2_rtg/node_logs/algl_stack_scan_node/stack_scan_business.log")
os.makedirs(os.path.dirname(_BUSINESS_LOG_PATH), exist_ok=True)

# 动态生成带日期的文件名
base_path = Path(_BUSINESS_LOG_PATH)
log_dir = base_path.parent
log_stem = base_path.stem  # e.g. "stack_scan_business"
log_ext = base_path.suffix # e.g. ".log"

_business_logger = logging.getLogger("stack_scan_business")
_business_logger.setLevel(logging.INFO)
if not _business_logger.handlers:
    # 每天午夜切割，保留 30 天
    _fh = TimedRotatingFileHandler(
        _BUSINESS_LOG_PATH,
        when="midnight",
        interval=1,
        backupCount=30,
        encoding="utf-8"
    )
    # 修改 namer 让后缀插入到 .log 之前
    _fh.namer = lambda name: f"{os.path.splitext(name.rsplit('.', 1)[0])[0]}.{name.rsplit('.', 1)[1]}{os.path.splitext(name.rsplit('.', 1)[0])[1]}"
    _formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    _fh.setFormatter(_formatter)
    _business_logger.addHandler(_fh)

_original_print = builtins.print
# 新增：ANSI 转义序列匹配（用于日志落盘前去除颜色控制符）
_ANSI_ESCAPE_RE = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")

def _log_print(*args, **kwargs):
    # 依然在控制台打印
    _original_print(*args, **kwargs)
    try:
        # 记录到业务日志器 (它会自动处理时间戳和文件写入)
        # 新增：写入日志前去掉 ANSI 颜色控制符，避免日志出现“[1;32m”这类乱码
        line_raw = " ".join(str(a) for a in args)
        line = _ANSI_ESCAPE_RE.sub("", line_raw)
        _business_logger.info(line)
    except Exception:
        pass
builtins.print = _log_print

class AlglStackScanNode(AlgorithmServiceNodeWithExceptionReporter[AlglStackScanConfig]):
    def __init__(self):
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        super().__init__(self.alg_dao.get_by_id(90))

        self.BayScan_publisher: Publisher = self.create_publisher(
            msg_type=BayScanMsg, topic="/algl/BayScanMsg", qos_profile=10
        )
        self.cv_br = CvBridge()
        qos_profile_sensor_data.depth = 3
        self.gantry_position_sub = self.create_subscription(
            GantryPosMsg,
            "/algl/GantryPosMsg",
            self._gantry_position_callback,
            qos_profile=qos_profile_sensor_data,
        )

        self.data_sync_sub = self.create_subscription(
            DataSyncMsg,
            "/rtg/data_sync",
            self._data_sync_callback,
            qos_profile=qos_profile_sensor_data,
        )

        self.plc_sub = self.create_subscription(
            PlcMsg,
            "/rtg/plc_topic_35",  # 这里换成你实际的 PLC 话题名
            self._plc_callback,
            qos_profile=qos_profile_sensor_data,
        )

        init_msg_subscriber(self, ResetScanRes, "/algl/ResetScanRes", self._reset_res_callback, qos=10)

        self.exec_sub = self.create_subscription(
            ExecStatusMsg,
            "/rtg/task_exec_status",
            self._exec_status_callback,
            qos_profile=qos_profile_sensor_data,
        )

        self.current_gantry_position_msg = GantryPosMsg()

        self.timer = self.create_timer(timer_period_sec=1, callback=self._timer_callback)

        self.seven_det = 0

        # -------- PLC 相关记忆与公共区 --------
        # 上一次 spreader_lock 状态（None 表示还没收到过 PLC）
        self._last_spreader_lock: bool | None = None
        # 新增：记录上一帧着箱状态，用于识别“刚进入着箱状态”的边沿
        self._last_spreader_landed: bool = False
        # 新增：缓存“刚进入着箱状态”时的 hoist_height，供后续锁变化时优先使用
        self._landed_entry_hoist_h: float | None = None

        # 作业下最近一次 ExecStatus 上报的箱高（2.6 or 2.9）但是一旦完成抓放箱就会清空
        self._last_object_height: float | None = None
        # 新增：抓箱前是否已收到有效 ExecStatus（action_type=2 且 object_height>0）
        self._has_valid_exec_before_grab: bool = False
        # 新增：抓箱待更正日志标志位，确保每个任务（着箱到离箱期间）仅记录一次
        self._pending_grab_logged: bool = False
        # 新增：高频日志频率控制，避免重复刷屏 (key: 错误标识, value: 是否已打印)
        self._error_log_states: Dict[str, bool] = {}
        # 新增：抓箱待更正事件缓存（当抓箱先到而 ExecStatus 后到时，用于后续更正）
        self._pending_grab_event: dict | None = None  # {"row": int, "hoist_h": float, "ts": time.time()}
        # 小车参考位置（你给的 7 个）
        self._trolley_ref_positions = [0.35, 3.58, 6.42, 9.26, 12.10, 14.91, 17.78]

        # 按排号记录最新的 PLC 状态：row -> {"trolley_pos": float, "locked": bool}
        # 只覆盖更新，不追加历史
        self.plc_row_state: Dict[int, Dict[str, float | bool]] = {}

        # 最近一次“抓/放箱相关”的 PLC 行号（由 _plc_callback 更新，ExecStatus 用它来决定改哪一排高度）
        self._last_plc_row_for_exec: int | None = None
        # 新增：本次周期是否发生了有效锁变化（用于删排前校验行号是否来自当前事件）
        self._lock_changed_in_cycle: bool = False
        # 新增：本次锁变化是否为“抓箱”事件（仅抓箱允许触发删排）
        self._close_lock_changed_in_cycle: bool = False
        # 新增：抓箱无任务后“持续隐藏”的排集合（仅在 <=20m 生效，>20m 由扫描恢复）
        self._hidden_rows_until_scan: set[int] = set()
        # 新增：ExecStatus 接收监测（用于“90s 未收到”告警）
        self._exec_status_watch_start_ts: float = time.time()
        self._last_exec_status_recv_ts: float | None = None
        self._exec_status_timeout_logged: bool = False

        # --- 业务逻辑业务日志器 (长期持有句柄) ---
        # 合并了 PLC 队列更新、融合冲突以及服务端的帧处理日志
        self.business_logger = _business_logger
        # self.business_logger.info("="*30 + " 堆场扫描节点启动 (New Session) " + "="*30)
        self.business_logger.info("="*30 + " 堆场扫描节点启动 (新会话) " + "="*30)  # 英文日志替换为中文
        # --------------------------------------------

        self.last_msg = None

        self.need_clear_bay_profile = False
        self._last_logged_rows: dict = {}  # 记录上次输出的 1~6 排数据，用于变化检测
        self._camera_sync_states: dict = {}  # 记录每路相机的同步状态，用于状态变化日志输出
        self._last_hoist_below_20_logged: bool = False # 记录是否已打印过低于20m的报告
        # 新增：>20m -> <=20m 瞬间强制发布控制（确保发布值与瞬间日志一致）
        self._force_publish_on_drop20: bool = False
        self._force_publish_rows_snapshot: dict[str, dict] = {}

        # ===== 智能日志触发控制 =====
        self._last_service_rows: dict[str, dict] = {}  # 记录各相机上次的服务端输出（用于检测变化）
        self._height_change_threshold: float = 0.15  # 高度变化阈值（米）
        self._trigger_inference_log: bool = False  # 推理日志触发标志（由 PLC 回调设置）
        # 新增：实时小车位置（仅来自当前同步帧PLC，取不到则为-1）
        self._latest_realtime_trolley_pos: float = -1.0

        # 标志位：当前这一轮是否处于”hoist_height > 20m（启用堆扫程序）
        self._plc_hoist_over_20: bool = False

        self.stack_scan_service_map: dict[str, StackScanService] = {}

        # key -> current session_id（节点侧追踪，便于会话切换处理）
        self.current_session_id_map: dict[str, int] = {}
        self._fused_rows_state: dict[str, dict] = {}
        self._yard_top_height: float = 17.6
        for camera_id, camera_config in self.ALGL_CONFIG.sensor_configs.cameras.items():
            sensor_config = StackScanSensorConfig(
                model_defaults=copy.deepcopy(self.ALGL_CONFIG.sensor_configs.model_defaults),
                cameras={camera_id: camera_config},
            )
            self.stack_scan_service_map[camera_id] = StackScanService(sensor_config)
            self.current_session_id_map[camera_id] = self.stack_scan_service_map[camera_id].session_id  # 初始会话号

    def _row_from_trolley_pos(self, trolley_pos: float) -> int | None:
        """
        根据 trolley_pos 在参考位置中找到最近的一排：
        - 返回值是排号（0~6）
        - 但 0 排不参与业务，返回 None 表示忽略。
        """
        if not self._trolley_ref_positions:
            return None

        best_idx = None
        best_diff = None

        for idx, ref in enumerate(self._trolley_ref_positions):
            diff = abs(trolley_pos - ref)
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_idx = idx

        # 你要求：第 0 排不考虑
        if best_idx is None or best_idx == 0:
            return None

        return int(best_idx)  # 1~6


    def _sync_plc_from_heap(self, rows_state: dict[str, dict]) -> None:
        """
        吊具 >20m 堆扫阶段融合（新版规则）：

        - 堆扫无该排：跳过
        - 堆扫有、PLC无：输出用堆扫，不更新 PLC 表
        - 堆扫有、PLC有：
            diff <= 2m：输出堆扫，并用堆扫高度回写 PLC hoist_height
            diff >  2m：输出改用 PLC（height + trolley_pos），PLC 表保持自身，不被堆扫覆盖
        """
        DIFF_TH = 2.0

        for row_int in range(1, 7):
            row_key = str(row_int)

            heap_info = rows_state.get(row_key)
            if not isinstance(heap_info, dict):
                continue

            # --- 1) heap height ---
            try:
                heap_h = float(heap_info.get("height", 0.0))
                if not np.isfinite(heap_h):
                    continue
            except Exception:
                continue

            plc_info = self.plc_row_state.get(row_int)

            # --- 2) heap有，PLC无：只输出堆扫，不更新 PLC ---
            if not isinstance(plc_info, dict):
                continue

            # --- 3) PLC height ---
            try:
                plc_h = float(plc_info.get("hoist_height", 0.0))
                if not np.isfinite(plc_h):
                    plc_h = 0.0
            except Exception:
                plc_h = 0.0

            diff = abs(heap_h - plc_h)

            if diff <= DIFF_TH:
                # 差异不大：输出堆扫，同时用堆扫高度校准 PLC 表
                plc_info["hoist_height"] = heap_h
                self.plc_row_state[row_int] = plc_info
                # rows_state 保持 heap，不需要动
            else:
                # 差异过大：信 PLC 输出（不再做 heap_h==0 强制清零）
                # 1) height 用 PLC
                try:
                    h_plc = float(plc_info.get("hoist_height", 0.0))
                    if np.isfinite(h_plc):
                        rows_state[row_key]["height"] = h_plc
                except Exception:
                    pass

                # 2) trolley_pos 用 PLC（如果有）
                try:
                    t_plc = float(plc_info.get("trolley_pos", 0.0))
                    if np.isfinite(t_plc):
                        rows_state[row_key]["trolley_direction_pos"] = t_plc
                except Exception:
                    pass

                # 注意：这里不回写 plc_row_state，PLC 保持自身状态


    def _merge_plc_override(self, scan_rows: dict[str, dict]) -> dict[str, dict]:
        """
        吊具 ≤20m 时，按排用 PLC 覆盖堆扫输出：

        - 基于 scan_rows（堆扫基准）做一份拷贝
        - 遍历 1~6 排：
            * 若该排有堆扫结果，PLC 没有 → 保持堆扫结果
            * 若堆扫 + PLC 都有 → 用 PLC 的 hoist_height / trolley_pos 覆盖这一排输出
        - 不会凭空生成只有 PLC 没有堆扫的排
        """
        out = copy.deepcopy(scan_rows)

        for row_int in range(1, 7):
            row_key = str(row_int)
            heap_info = out.get(row_key)  # 堆扫这一排
            plc_info = self.plc_row_state.get(row_int)  # PLC 状态表这一排

            # 堆扫没有这排 → 直接跳过（保持无/空）
            if not heap_info:
                continue

            # 堆扫有这排，但 PLC 没有 → 输出保持堆扫
            if plc_info is None:
                continue

            row_dict = heap_info.copy()

            # 1) 覆盖高度：PLC hoist_height -> height
            try:
                # 新增：收敛方案——禁用 None 覆盖路径，仅保留“删排 -> state=0”表达未识别
                if plc_info.get("hoist_height") is not None:
                    h = float(plc_info["hoist_height"])
                    if np.isfinite(h):
                        row_dict["height"] = h
            except Exception:
                err_msg = f"[_merge_plc_override] 行 {row_key} hoist_height 覆盖失败: {traceback.format_exc()}"
                self.logger.error(err_msg)
                self.business_logger.error(err_msg)

            # 2) 覆盖小车位置：PLC trolley_pos -> trolley_direction_pos
            try:
                if plc_info.get("trolley_pos") is not None:
                    t = float(plc_info["trolley_pos"])
                    if np.isfinite(t):
                        row_dict["trolley_direction_pos"] = t
            except Exception:
                err_msg = f"[_merge_plc_override] 行 {row_key} trolley_pos 覆盖失败: {traceback.format_exc()}"
                self.logger.error(err_msg)
                self.business_logger.error(err_msg)

            out[row_key] = row_dict

        return out

    def _build_min_row_from_plc(self, row: int, plc_info: dict) -> dict:
        """
        PLC 生成一条最小可用 row dict：
        - 保证 timer 不会因为缺排输出 0
        - 后续堆扫来了还能覆盖 size/左右高/冲突状态等
        """
        h = 0.0
        tpos = 0.0
        try:
            v = plc_info.get("hoist_height", None)
            if v is not None:
                h = float(v)
                if not np.isfinite(h):
                    h = 0.0
        except Exception:
            h = 0.0

        try:
            v = plc_info.get("trolley_pos", None)
            if v is not None:
                tpos = float(v)
                if not np.isfinite(tpos):
                    tpos = 0.0
        except Exception:
            tpos = 0.0

        return {
            "size": None,
            "height": h,
            "trolley_direction_pos": tpos,
            "gantry_direction_pos": 0.0,
            "left_height": None,
            "right_height": None,
            "conflict_state": 1,
            "conflict_height": None,
        }

    def _refresh_fused_from_plc(self, row: int) -> None:
        """
        用 PLC 的该排状态刷新堆扫历史视图 _fused_rows_state：
          - height    <- plc_row_state[row]["hoist_height"]
          - trolley   <- plc_row_state[row]["trolley_pos"]
        在放箱（自动/手动）之后调用。
        """
        try:
            # 新增：处于“持续隐藏”集合的排，在 <=20m 阶段不允许被 PLC 刷新补回
            if row in getattr(self, "_hidden_rows_until_scan", set()):
                return
            plc_info = self.plc_row_state.get(row)
            if not plc_info:
                return

            row_key = str(row)

            fused_rows = getattr(self, "_fused_rows_state", None)
            if not isinstance(fused_rows, dict):
                fused_rows = {}

            #若历史没有该排，先补一条最小 dict（避免缺排/字段缺失）    
            if row_key not in fused_rows or not isinstance(fused_rows.get(row_key), dict):
                fused_rows[row_key] = self._build_min_row_from_plc(row, plc_info)

            row_state = fused_rows.get(row_key, {})

            # 1) 高度：hoist_height -> height
            try:
                if plc_info.get("hoist_height") is not None:
                    h = float(plc_info["hoist_height"])
                    if np.isfinite(h):
                        row_state["height"] = h
            except Exception:
                err_msg = f"[_refresh_fused_from_plc] 行 {row_key} 刷新 height 失败: {traceback.format_exc()}"
                self.logger.error(err_msg)
                self.business_logger.error(err_msg)

            # 2) 小车位置：trolley_pos -> trolley_direction_pos
            try:
                if plc_info.get("trolley_pos") is not None:
                    t = float(plc_info["trolley_pos"])
                    if np.isfinite(t):
                        row_state["trolley_direction_pos"] = t
            except Exception:
                err_msg = f"[_refresh_fused_from_plc] 行 {row_key} 刷新 trolley_direction_pos 失败: {traceback.format_exc()}"
                self.logger.error(err_msg)
                self.business_logger.error(err_msg)

            fused_rows[row_key] = row_state
            self._fused_rows_state = fused_rows

        except Exception:
            err_msg = f"[_refresh_fused_from_plc] 异常: {traceback.format_exc()}"
            self.logger.error(err_msg)
            self.business_logger.error(err_msg)

    def _gantry_position_callback(self, msg: GantryPosMsg):
        try:
            if self.current_gantry_position_msg.gantry_pos:
                if abs(msg.offset_from_bay_center) > self.ALGL_CONFIG.offset_from_bay_center_threshold:
                    for stack_scan_service in self.stack_scan_service_map.values():
                        stack_scan_service.reset_res()
                    self.need_clear_bay_profile = True
                    self.plc_row_state.clear()
                    self._fused_rows_state.clear()
                    # 新增：换贝时同步清空“持续隐藏排”集合
                    self._hidden_rows_until_scan.clear()
                    self._last_plc_row_for_exec = None
                    self._last_spreader_lock = None
                    self._plc_hoist_over_20 = False
            self.current_gantry_position_msg = msg
            # 成功解析后，重置标志
            self._error_log_states["gantry_pos_err"] = False
        except Exception as e:
            # 仅在第一次解析失败时打印错误日志，防止每帧刷屏
            if not self._error_log_states.get("gantry_pos_err"):
                # err_msg = f"Failed to get gantry position message: {traceback.format_exc()}"
                err_msg = f"获取大车位置消息失败: {traceback.format_exc()}"  # 英文日志替换为中文
                self.logger.error(err_msg)
                self.business_logger.error(err_msg)
                self._error_log_states["gantry_pos_err"] = True

    def _reset_res_callback(self, msg: ResetScanRes):
        """ 清空堆场扫描缓存 """
        # warn_msg = f"recv ResetScanRes"
        warn_msg = f"收到重置扫描结果的请求"  # 英文日志替换为中文
        self.logger.warning(warn_msg)
        self.business_logger.warning(warn_msg)
        for stack_scan_service in self.stack_scan_service_map.values():
            stack_scan_service.reset_res()
        self.need_clear_bay_profile = True
        self.plc_row_state.clear()
        self._fused_rows_state.clear()
        self._last_plc_row_for_exec = None
        self._last_spreader_lock = None
        self._plc_hoist_over_20 = False
        self._timer_callback()

    # region device_callback
    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        pass

    def _camera_callback(self, msg: CameraMsg):
        pass

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        pass

    def _lidar_callback(self, msg: PointCloud2, id: int):
        pass

    def _exec_status_callback(self, msg: ExecStatusMsg):
        """
        动作执行状态回调：
          - action_type: int 动作类型，1=park 2=抓箱 3=放箱
          - object_height: int 集装箱箱高，协议约定为 2.6/2.9
        """
        try:
            if msg is None:
                self.business_logger.warning("ExecStatus 消息为空")
                return

            # 新增：记录“已收到 ExecStatus 消息”的时间戳（无论字段是否可解析）
            now_ts = time.time()
            self._last_exec_status_recv_ts = now_ts
            # 新增：若之前报过“超时未收到”，收到后打印一次恢复日志并复位标志
            if self._exec_status_timeout_logged:
                try:
                    self.business_logger.info("[执行状态] ExecStatus 已恢复接收")
                except Exception:
                    pass
                self._exec_status_timeout_logged = False

            # 解析字段
            try:
                action_type = int(msg.action_type)
                obj_h = float(msg.object_height)
                # 成功解析后，重置标志
                self._error_log_states["exec_status_parse_err"] = False
            except Exception:
                # 仅在第一次解析失败时打印错误日志，防止每帧刷屏
                if not self._error_log_states.get("exec_status_parse_err"):
                    err_msg = (
                        f"[ExecStatus] 字段解析失败: 动作类型={getattr(msg, 'action_type', None)}, "
                        f"箱高={getattr(msg, 'object_height', None)}"
                    )
                    self.logger.error(err_msg)
                    self.business_logger.error(err_msg)
                    self._error_log_states["exec_status_parse_err"] = True

                return

            # 只对抓箱/放箱关心高度
            if action_type not in (2, 3):  # 1=park 不处理
                return

            # 只记录这次自动作业的箱高（2.6 / 2.9），真正加减高度由 PLC 回调决定
            if obj_h > 0:
                self._last_object_height = obj_h
                # 新增：标记“抓箱前已收到有效 ExecStatus”
                if action_type == 2:
                    self._has_valid_exec_before_grab = True
                
                # 新增：若存在“抓箱待更正”缓存，则在小时间窗内用本次 object_height 做一次补偿回写
                # - 仅抓箱（action_type==2）需要更正；放箱不使用 delta_h
                # - 时间窗可调，这里设定为 1.5s，避免跨事件误改
                try:
                    if action_type == 2:
                        pend = getattr(self, "_pending_grab_event", None)  # 读取抓箱待更正缓存
                        if isinstance(pend, dict):
                            row_p = int(pend.get("row", -1))
                            hoist_h_p = float(pend.get("hoist_h", 0.0))
                            ts_p = float(pend.get("ts", 0.0))
                            # 时间窗判断（单位：秒）
                            if row_p in (1, 2, 3, 4, 5, 6) and (time.time() - ts_p) <= 1.5:
                                # 重新计算更正后的新高度，并套用抓箱保护阈值
                                new_h_corr = hoist_h_p - float(obj_h)
                                if new_h_corr < 1.0:
                                    new_h_corr = 0.0
                                # 回写该排 PLC 行状态表
                                st_corr = self.plc_row_state.get(row_p, {})
                                st_corr["hoist_height"] = float(new_h_corr)
                                self.plc_row_state[row_p] = st_corr
                                # 记录更正日志
                                try:
                                    # --- 优化：改用业务日志器记录 ---
                                    self.business_logger.info(
                                        f"[PLC][抓箱更正] 第{row_p}排, "
                                        f"吊具高={hoist_h_p:.3f}, 箱高={float(obj_h):.3f}, "
                                        f"更正后高度={new_h_corr:.3f}"
                                    )

                                except Exception:
                                    err_msg = "[PLC] 写入 grab_correction 业务日志失败"
                                    self.logger.error(err_msg)
                                    self.business_logger.error(err_msg)
                        
                except Exception:
                    err_msg = "抓箱补偿更正失败"
                    self.logger.error(err_msg)
                    self.business_logger.error(err_msg)
                finally:
                    # 新增：无论是否更正成功，都清空一次性 pending 缓存，避免跨事件污染
                    self._pending_grab_event = None
                
            # 记一条日志方便排查
            try:
                # --- 优化：改用业务日志器记录 ---
                self.business_logger.info(
                    f"[ExecStatus] 收到动作: action_type={action_type}, object_height={obj_h:.3f}, "
                    f"_last_object_height={self._last_object_height}"
                )

            except Exception:
                # self.logger.error(f"[ExecStatus] 写入 业务日志 失败: {traceback.format_exc()}")
                self.logger.error(f"[执行状态] 写入 业务日志 失败: {traceback.format_exc()}")  # 英文日志替换为中文

        except Exception:
            err_msg = f"_exec_status_callback 异常: {traceback.format_exc()}"
            self.logger.error(err_msg)
            self.business_logger.error(err_msg)

    def _plc_callback(self, msg: PlcMsg):
        try:
            #读取门控：True=着箱，False=未着箱
            landed = False
            try:
                landed = bool(getattr(msg, "_spreader_landed", False))
            except Exception:
                landed = False

            # 新增：在回调一开始先尝试解析当前消息高度（后续用于“入着箱高度”缓存）
            hoist_h_msg = None
            try:
                hoist_h_msg = float(msg.hoist_height)
            except Exception:
                hoist_h_msg = None

            # 新增：识别“未着箱 -> 着箱”边沿，并在边沿处缓存一次高度
            if landed and (not self._last_spreader_landed):
                self._landed_entry_hoist_h = hoist_h_msg
                # 新增日志1：记录刚进入着箱时缓存的高度
                try:
                    self.business_logger.info(
                        f"[PLC][landed_edge] 缓存入着箱高度 landed_entry_hoist_h={self._landed_entry_hoist_h}"
                    )
                except Exception:
                    pass

            cur_lock = bool(msg.spreader_lock)

            # 首次收到：仅记忆锁状态，不写状态表
            if self._last_spreader_lock is None:
                self._last_spreader_lock = cur_lock
                # 新增：首次帧也同步着箱状态记忆，避免下一帧边沿判断偏差
                self._last_spreader_landed = landed
                return
            # 未在着箱状态不进行plc的更新
            if not landed:
                self._last_spreader_lock = cur_lock
                # 新增：离开着箱状态时清空“入着箱高度”缓存，避免跨任务污染
                self._landed_entry_hoist_h = None
                self._pending_grab_logged = False
                # 新增：更新着箱状态记忆
                self._last_spreader_landed = landed
                return
        
            last_lock = self._last_spreader_lock

            # 仅在锁状态变化时更新
            if cur_lock != last_lock:
                # 新增：标记本次回调发生了锁变化
                self._lock_changed_in_cycle = True
                # False->True 闭锁(抓箱), True->False 开锁(放箱)
                is_close = (not last_lock and cur_lock)
                is_open = (last_lock and not cur_lock)
                # 新增：只记录“是否抓箱锁变化”，用于后续删排门控
                self._close_lock_changed_in_cycle = bool(is_close)

                # 新增：锁变化时优先使用“刚进入着箱状态”缓存高度；若无缓存则退回当前消息高度
                hoist_h_raw = None
                hoist_h_source = "none"
                if self._landed_entry_hoist_h is not None:
                    hoist_h_raw = float(self._landed_entry_hoist_h)
                    hoist_h_source = "吊具高度为着箱缓存"
                    # 成功获取后，重置日志标志
                    self._error_log_states["plc_hoist_err"] = False
                elif hoist_h_msg is not None:
                    hoist_h_raw = float(hoist_h_msg)
                    hoist_h_source = "吊具高度为实时获取"
                    # 成功获取后，重置日志标志
                    self._error_log_states["plc_hoist_err"] = False
                else:
                    # 仅在第一次解析失败时打印错误日志，防止每帧刷屏
                    if not self._error_log_states.get("plc_hoist_err"):
                        err_msg = "[PLC] hoist_height 解析失败: 入着箱缓存与当前消息都不可用"
                        self.logger.error(err_msg)
                        self.business_logger.error(err_msg)
                        self._error_log_states["plc_hoist_err"] = True

                trolley_pos = None
                try:
                    trolley_pos = float(msg.trolley_pos)
                    # 新增：锁变化瞬间记录小车位置解析成功
                    try:
                        self.business_logger.info(
                            f"[PLC][锁变化-小车位置] 锁变化={last_lock}->{cur_lock}, 小车位置={trolley_pos:.3f}, 解析成功=True"
                        )
                    except Exception:
                        pass
                    # 成功解析后，重置日志标志
                    self._error_log_states["plc_trolley_err"] = False
                except Exception:
                    # 新增：锁变化瞬间记录小车位置解析失败
                    try:
                        self.business_logger.warning(
                            f"[PLC][锁变化-小车位置] 锁变化={last_lock}->{cur_lock}, 小车位置原始值={getattr(msg, 'trolley_pos', None)}, 解析成功=False"
                        )
                    except Exception:
                        pass
                    # 仅在第一次解析失败时打印错误日志，防止每帧刷屏
                    if not self._error_log_states.get("plc_trolley_err"):
                        err_msg = f"[PLC] trolley_pos 解析失败: {traceback.format_exc()}"
                        self.logger.error(err_msg)
                        self.business_logger.error(err_msg)
                        self._error_log_states["plc_trolley_err"] = True

                if trolley_pos is not None:
                    row = self._row_from_trolley_pos(trolley_pos)
                    # 新增：锁变化瞬间记录排号映射结果
                    try:
                        self.business_logger.info(
                            f"[PLC][锁变化-排号映射] 小车位置={trolley_pos:.3f}, 映射排号={row}"
                        )
                    except Exception:
                        pass
                    if row is not None and row != 0:
                        # 行号给 ExecStatus / 堆扫融合用
                        self._last_plc_row_for_exec = row

                        # 取一个本次的 hoist_height 作为基准
                        # 若本次解析失败，就退回已有 hoist_height
                        st = self.plc_row_state.get(row, {})
                        st["trolley_pos"] = trolley_pos
                        st["locked"] = cur_lock

                        if hoist_h_raw is None:
                            try:
                                hoist_h = float(st.get("hoist_height", 0.0))
                            except Exception:
                                hoist_h = 0.0
                        else:
                            hoist_h = hoist_h_raw

                        # ---------- 统一 delta_h：优先 ExecStatus 的 object_height，否则 2.6 ----------
                        # 新增日志2：记录本次锁变化使用的高度来源
                        try:
                            self.business_logger.info(
                                f"[PLC][吊具高度来源] 第{row}排, 来源={hoist_h_source}, "
                                f"入着箱缓存高度={self._landed_entry_hoist_h}, 当前消息高度={hoist_h_msg}, 使用高度={hoist_h}"
                            )
                        except Exception:
                            pass

                        delta_h = 0
                        obj_h_cache = getattr(self, "_last_object_height", None)
                        if obj_h_cache is not None:
                            try:
                                obj_h_cache = float(obj_h_cache)
                                if 1.0 <= obj_h_cache <= 3.5:
                                    delta_h = obj_h_cache
                            except Exception:
                                # obj_h_cache 异常就忽略，回退默认 2.6
                                obj_h_cache = None

                        new_h = st.get("hoist_height", 0.0)
                        action_str = "none"

                        # 新增：最稳方案——在 delta_h 已计算完成后再打印状态报告
                        if not self._plc_hoist_over_20:
                            try:
                                if is_close:
                                    self._log_current_bay_status(
                                        "抓箱前，锁状态即将 [开->闭]，记录各排高度",
                                        target_row=row,
                                        delta_h=delta_h
                                    )
                                elif is_open:
                                    self._log_current_bay_status(
                                        "放箱前，锁状态即将 [闭->开]，记录各排高度",
                                        target_row=row,
                                        delta_h=delta_h
                                    )
                            except Exception:
                                pass

                        if is_close:
                            # 新增：仅当抓箱前未收到有效 ExecStatus，才触发 None 特例
                            if not self._has_valid_exec_before_grab:
                                new_h = None
                                st["hoist_height_source"] = "grab_no_exec_before_close"
                            else:
                                # 新增：已收到有效 ExecStatus 时，不触发 None 特例，先保持当前高度
                                st["hoist_height_source"] = "grab_exec_ready"
                            action_str = "grab"
                            # 抓箱统一缓存“待更正事件”，等待 ExecStatus(action_type=2) 回写高度
                            # 目的：在极短时间窗内（ExecStatus 紧随其后到达）用 object_height 做一次补偿回写
                            try:
                                self._pending_grab_event = {
                                    "row": int(row),  # 抓箱涉及的排
                                    "hoist_h": float(hoist_h),  # 当下 PLC hoist 高度基准
                                    "ts": time.time(),  # 事件时间戳
                                }
                                # 仅在每个着箱任务中记录一次，防止日志过多
                                if not self._pending_grab_logged:
                                    self.logger.debug(f"[PLC] 设置待抓取任务: row={row}, hoist_h={hoist_h}")  # 英文日志替换为中文
                                    self._pending_grab_logged = True
                            except Exception:
                                self._pending_grab_event = None  # 容错：异常则不缓存
                            finally:
                                # 新增：该次抓箱已消费标志，避免影响下一次抓箱判断
                                self._has_valid_exec_before_grab = False
                        elif is_open:
                            # 开锁：放箱 → 高度直接等于 hoist_h
                            new_h = hoist_h
                            action_str = "put"
                            # 新增：放箱时清理抓箱“无任务特例”标记，避免放箱触发删排逻辑
                            st.pop("hoist_height_source", None)

                        st["hoist_height"] = new_h
                        self.plc_row_state[row] = st

                        # 放箱抓箱都要刷新：刷新堆扫历史视图（解决空排未及时刷新问题）
                        if is_open or is_close:
                            self._refresh_fused_from_plc(row)

                        # ---------- 日志 ----------
                        try:
                            # --- 优化：改用业务日志器记录 ---
                            self.business_logger.info(
                                f"[PLC][lock_change] 第{row}排 锁状态 {last_lock}->{cur_lock}, "
                                f"hoist_h={hoist_h:.3f}, delta_h={delta_h:.3f}, "
                                f"new_h={new_h}, action={action_str}, 状态={st}, "
                                f"_last_object_height_used={obj_h_cache}"
                            )

                        except Exception:
                            self.logger.error(f"[PLC] 写入 业务日志 失败: {traceback.format_exc()}")
                else:
                    # 新增：锁变化瞬间未拿到可用 trolley_pos，便于排查“删排未触发”原因
                    try:
                        self.business_logger.warning(
                            f"[PLC][锁变化-排号映射] 锁变化={last_lock}->{cur_lock}, 映射排号=None, 原因=小车位置不可用"
                        )
                    except Exception:
                        pass

                # ✅ 核心：一次抓/放箱锁变化处理完就清空（自动/手动都一样）
                self._last_object_height = None
                self._has_valid_exec_before_grab = False

            # 更新记忆的锁状态
            self._last_spreader_lock = cur_lock
            # 新增：更新记忆的着箱状态
            self._last_spreader_landed = landed

        except Exception:
            err_msg = f"_plc_callback 异常: {traceback.format_exc()}"
            self.logger.error(err_msg)
            self.business_logger.error(err_msg)

    def _sync_callback(self, *msgs):
        pass

    def _rtk_callback(self, msg: RtkMsg):
        pass

    def _laser_callback(self, msg):
        pass

    def _check_service_rows_changed(self, cam_id: str, current_rows: dict) -> tuple[bool, dict]:
        """
        检查服务端输出是否有变化（用于智能触发推理日志）
        返回: (是否有变化, 变化详情字典)

        变化详情格式: {
            "row_1": {"old_h": 5.2, "new_h": 5.4, "diff": 0.2},
            "row_2": {"old_h": None, "new_h": 7.8, "diff": "新增"},
            ...
        }
        """
        last_rows = self._last_service_rows.get(cam_id, {})

        # 首次运行，记录当前状态
        if not last_rows:
            self._last_service_rows[cam_id] = copy.deepcopy(current_rows)
            return True, {"reason": "首次有数据"}

        # 检查各排是否有变化
        has_change = False
        change_details = {}

        for row_key in set(list(current_rows.keys()) + list(last_rows.keys())):
            if row_key == "0":  # 跳过 row_index=0（场景最高高度）
                continue

            curr = current_rows.get(row_key)
            last = last_rows.get(row_key)

            # 排的存在性变化（新增或删除）
            if curr is None and last is not None:
                has_change = True
                try:
                    h_last = float(last.get("height", 0.0))
                    change_details[f"row_{row_key}"] = {
                        "old_h": h_last,
                        "new_h": None,
                        "diff": "删除"
                    }
                except Exception:
                    pass
                continue

            if curr is not None and last is None:
                has_change = True
                try:
                    h_curr = float(curr.get("height", 0.0))
                    change_details[f"row_{row_key}"] = {
                        "old_h": None,
                        "new_h": h_curr,
                        "diff": "新增"
                    }
                except Exception:
                    pass
                continue

            # 两者都存在，检查高度变化
            if curr and last:
                try:
                    h_curr = float(curr.get("height", 0.0))
                    h_last = float(last.get("height", 0.0))
                    diff = abs(h_curr - h_last)
                    if diff > self._height_change_threshold:
                        has_change = True
                        change_details[f"row_{row_key}"] = {
                            "old_h": h_last,
                            "new_h": h_curr,
                            "diff": diff
                        }
                except Exception:
                    pass

        # 更新记录
        if has_change:
            self._last_service_rows[cam_id] = copy.deepcopy(current_rows)

        return has_change, change_details

    def _data_sync_callback(self, sync_msg: DataSyncMsg):
        # 1) 建立 id -> 数据 索引
        plc_map: Dict[str, PlcMsg] = {}
        lidar_map: Dict[str, np.ndarray] = {}
        cam_map: Dict[str, np.ndarray] = {}
        # PLC
        for plc_msg in sync_msg.plc_msg_list:
            plc_map[str(plc_msg.plc_id)] = plc_msg

        # 点云
        for pc in sync_msg.pointcloud_list:
            pts = pc2_to_ndarray(pc)
            lidar_map[pc.header.frame_id] = pts
        # 相机
        for image in sync_msg.camera_frame_list:
            cam_map[image.header.frame_id] = self.cv_br.imgmsg_to_cv2(image)

        # 2) 只遍历已有服务的三元组键
        count = 0
        # 新增：本次同步帧内的实时小车位置（任一路有效PLC即可更新）
        latest_trolley_pos_in_cycle = None

        for cam_id, service in self.stack_scan_service_map.items():
            img = cam_map.get(cam_id)
            camera_config = self.ALGL_CONFIG.sensor_configs.cameras[cam_id]
            plc_id = camera_config.plc_id
            plc = plc_map.get(plc_id)

            pt_groups: list[dict] = []
            for lidar_id, lidar_config in camera_config.lidars.items():
                pts = lidar_map.get(lidar_id)
                if pts is None:
                    break
                pt_groups.append({"points": pts, "T": lidar_config.extrinsics})

            lidar_config_len = len(camera_config.lidars)
            
            # --- 新增：相机数据健康状态监测日志 ---
            current_state = "ok"
            if img is None:
                current_state = "error_img"
            elif lidar_config_len > 0 and len(pt_groups) != lidar_config_len:
                current_state = "error_pts"
            elif plc is None:
                current_state = "error_plc"
            else:
                # 细化检测：即便 plc 对象存在，也要检查关键的 hoist_height 字段
                try:
                    _h = float(getattr(plc, "hoist_height", -1))
                    if _h < 0:
                        current_state = "error_hoist_h"
                except Exception:
                    current_state = "error_hoist_h"
            
            # 只有当状态发生变化时才打印
            last_state = self._camera_sync_states.get(cam_id)
            if current_state != last_state:
                ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                if current_state == "ok":
                    # print(f"{ts} [Node] 相机数据恢复正常: 相机ID={cam_id}")
                    print(f"{ts} [节点] 相机数据恢复正常: 相机ID={cam_id}")  # 英文日志替换为中文
                elif current_state == "error_hoist_h":
                    # print(f"{ts} [Node] 相机数据同步异常: 相机ID={cam_id}, 原因: 无法获取有效的吊具高度(hoist_height)")
                    print(f"{ts} [节点] 相机数据同步异常: 相机ID={cam_id}, 原因: 无法获取有效的吊具高度(hoist_height)")  # 英文日志替换为中文
                else:
                    # print(f"{ts} [Node] 相机数据同步异常: 相机ID={cam_id}, 原因={current_state}")
                    print(f"{ts} [节点] 相机数据同步异常: 相机ID={cam_id}, 原因={current_state}")  # 英文日志替换为中文
                self._camera_sync_states[cam_id] = current_state
            # ------------------------------------

            if img is None:
                # print("img数据异常")
                continue
            if lidar_config_len > 0 and len(pt_groups) != lidar_config_len:
                # print("pts数据异常")
                continue
            if plc is None or current_state == "error_hoist_h":
                # print("plc数据异常或吊具高度无效")
                continue
            # 新增：记录“实时小车位置”（来自当前同步帧PLC，不走历史缓存）
            try:
                _tp = float(plc.trolley_pos)
                if np.isfinite(_tp):
                    latest_trolley_pos_in_cycle = _tp
            except Exception:
                pass
            # print('数据正常')
            slot_size = self.current_gantry_position_msg.bay_size
            # 安全获取 hoist_height，防止后续逻辑崩溃
            try:
                cur_hoist_h = float(plc.hoist_height)
            except Exception:
                cur_hoist_h = 0.0

            if cur_hoist_h > 20 and self.current_gantry_position_msg._auto_steering_permit:
                # 吊具高度 > 20m：允许堆扫，启用”原来的旧程序”
                self._plc_hoist_over_20 = True
                self._last_hoist_below_20_logged = False # 重置标志，准备下次进入20m

                # ===== 智能判断是否启用推理日志 =====
                # 规则1：吊具 >20m 时，只有服务端输出有变化才记录
                # 先获取当前服务端结果（触发前的状态）
                current_service_rows = self.stack_scan_service_map[cam_id].get_result().get("rows", {})
                has_change, change_details = self._check_service_rows_changed(cam_id, current_service_rows)

                # 如果有变化，记录变化详情
                if has_change:
                    try:
                        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        # print(f"\n[{ts}] [Node][服务端输出变化检测] 相机ID={cam_id}")
                        print(f"\n[{ts}] [节点][服务端输出变化检测] 相机ID={cam_id}")  # 英文日志替换为中文

                        # 检查是否是首次数据
                        if "reason" in change_details:
                            print(f"  > {change_details['reason']}")
                        else:
                            # 打印各排变化详情
                            for row_key, detail in change_details.items():
                                if isinstance(detail.get("diff"), str):
                                    print(f"  > 第 {row_key} 排: {detail['diff']} (旧={detail.get('old_h')}, 新={detail.get('new_h')})")
                                else:
                                    print(f"  > 第 {row_key} 排: 高度变化 {detail.get('old_h', 0):.2f}米 -> {detail.get('new_h', 0):.2f}米 (差异={detail.get('diff', 0):.2f}米)")            
                    except Exception:
                        pass

                # 传递 do_log 到服务端（记录本次推理过程）
                service.input_data(
                    {
                        "points": pt_groups,
                        "img": img,
                        "plc_info": {"trolley_pos": plc.trolley_pos},
                        "slot_size": slot_size,
                        "do_log": has_change,  # 有变化才记录本次推理
                    }
                )
            else:
                # 吊具高度 ≤ 20m：认为现在更应该相信 PLC 的高度，而不是旧堆扫结果
                enable_log = False  # 默认不记录服务端推理日志

                # ✅ 修复：在修改标志前检测状态切换
                if self._plc_hoist_over_20 and not self._last_hoist_below_20_logged:
                    # 规则2：刚从 >20m 降到 ≤20m 的瞬间，记录一次完整推理过程
                    enable_log = True
                    target_row = self._row_from_trolley_pos(plc.trolley_pos)
                    self._log_current_bay_status("吊具高度低于20m，记录最后的扫描结果", target_row=target_row)
                    # 新增：缓存“降到20m瞬间”的融合快照，供下一次 timer 强制发布
                    try:
                        self._force_publish_rows_snapshot = copy.deepcopy(getattr(self, "_fused_rows_state", {}))
                    except Exception:
                        self._force_publish_rows_snapshot = {}
                    self._force_publish_on_drop20 = True
                    self._last_hoist_below_20_logged = True

                # 20m以下仍然需要调用服务（用于更新内部状态），但不记录推理日志
                # 规则3（锁状态变化）只输出节点侧融合结果，不需要服务端推理日志
                service.input_data(
                    {
                        "points": pt_groups,
                        "img": img,
                        "plc_info": {"trolley_pos": plc.trolley_pos},
                        "slot_size": slot_size,
                        "do_log": enable_log,  # 只有规则2时为True
                    }
                )

                # ✅ 修复：在检测完状态切换后再修改标志
                self._plc_hoist_over_20 = False

            count += 1

        # 新增：一帧结束后统一落盘实时小车位置；取不到就强制-1
        if latest_trolley_pos_in_cycle is not None:
            self._latest_realtime_trolley_pos = float(latest_trolley_pos_in_cycle)
        else:
            self._latest_realtime_trolley_pos = -1.0

        self.logger.trace(f"on_data_sync_callback_finish: group_count={count}")

    def _log_current_bay_status(self, reason: str, target_row: int = None, delta_h: float = None):
        """
        辅助函数：打印当前 1-6 排的高度、层数及可选的目标排高度信息
        """
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        h_list = []
        tier_list = []
        for i in range(1, 7):
            info = self._fused_rows_state.get(str(i))
            if info:

                # 新增：兼容 height=None 的特例显示，避免日志阶段 float(None) 异常
                h_raw = info.get("height", 0.0)
                if h_raw is None:
                    h_list.append(None)
                    tier_list.append(-1)
                else:
                    h = float(h_raw)
                    h_list.append(round(h, 2))
                    # 统一使用与 stack_scan_service 一致的层数推算逻辑：floor((h + 0.2) / 2.6)
                    tier_list.append(int(np.floor((h + 0.2) / 2.6)) if h > 0 else 0)
            else:
                h_list.append(-1)
                tier_list.append(-1)
        
        # print(f"\n[{ts}] [Node][StatusReport] 原因: {reason}")
        print(f"\n[{ts}] [节点][状态报告] 原因: {reason}")  # 英文日志替换为中文
        print(f"  > 抓放前高度参照列表: {h_list}")
        print(f"  > 抓放前层数参照列表: {tier_list}")
        if target_row is not None:
            if delta_h is not None:
                print(f"  > 目标排 (第 {target_row}排)，准备抓取/放下高度: {round(delta_h, 2)}")
            else:
                print(f"  > 目标排 (第 {target_row}排)，未获取到单个任务箱高")
        print("-" * 40)

    def _check_and_log_updates(self, current_result: dict):
        """
        检查当前堆扫结果与上一次输出的结果是否有显著差异，若有则打印输出。
        """
        if not current_result:
            return

        has_update = False
        update_info = []

        # 遍历 1-6 排检查更新
        for i in range(1, 7):
            key = str(i)
            new_info = current_result.get(key)
            old_info = self._last_logged_rows.get(key)

            # 判定更新的标准：
            # 1. 原本没有，现在有了
            # 2. 原本有，现在没了
            # 3. 高度变化超过阈值 (如 0.1m)
            # 4. 尺寸变化
            # 5. 冲突状态变化
            
            if new_info is None and old_info is None:
                continue
            
            if (new_info is None and old_info is not None) or (new_info is not None and old_info is None):
                has_update = True
                if new_info:
                    reason = new_info.get("fuse_reason", "新增")
                    update_info.append(f"第 {key} 排: {reason}")
                else:
                    update_info.append(f"第 {key} 排: 已移除")
                continue
            
            # 两者都有，比对细节
            try:
                h_new = float(new_info.get("height", 0.0))
                h_old = float(old_info.get("height", 0.0))
                s_new = str(new_info.get("size", ""))
                s_old = str(old_info.get("size", ""))
                c_new = int(new_info.get("conflict_state", 1))
                c_old = int(old_info.get("conflict_state", 1))

                if abs(h_new - h_old) > 0.1 or s_new != s_old or c_new != c_old:
                    reason = new_info.get("fuse_reason", "更新")
                    has_update = True
                    update_info.append(f"第 {key} 排: {reason} (高度:{h_old:.2f}米->{h_new:.2f}米, 尺寸:{s_old}->{s_new}, 冲突:{c_old}->{c_new})")
            except Exception:
                has_update = True
                update_info.append(f"第 {key} 排: 数据异常/刷新")

        if has_update:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n[{ts}] === 堆扫数据更新分析 ===")
            for info in update_info:
                print(f"  > {info}")
            
            # 打印当前完整状态预览
            show_h = []
            show_r = []
            
            # 获取当前小车的物理位置
            cur_trolley_pos = -1.0
            # 新增：改为只使用实时解算值（来自当前同步帧PLC）；取不到就保持-1
            try:
                _rt = float(getattr(self, "_latest_realtime_trolley_pos", -1.0))
                cur_trolley_pos = _rt if np.isfinite(_rt) else -1.0
            except Exception:
                cur_trolley_pos = -1.0

            for i in range(1, 7):
                info = current_result.get(str(i))
                if info:
                    show_h.append(round(float(info.get("height", 0.0)), 2))
                    show_r.append(info.get("fuse_reason", "无数据"))
                else:
                    show_h.append(-1)
                    show_r.append("无数据")
            # \033[1;32m 表示加粗绿色，\033[0m 表示重置颜色
            print(f"\033[1;32m  >>> [实际汇总发送] 汇总各排高度: {show_h}\033[0m")  
            print(f"\033[1;32m  >>> [实际汇总发送] 小车当前位置: {round(cur_trolley_pos, 2)}\033[0m")  
            print(f"\033[1;32m  >>> [实际汇总发送] 各排得出汇总原因: {show_r}\033[0m")  
            # 更新缓存
            self._last_logged_rows = copy.deepcopy(current_result)

    def _timer_callback(self):
        try:
            show = []
            show2 = []
            show3 = []

            # 新增：ExecStatus 90s 接收超时监测（仅打印一次，避免刷屏）
            try:
                _now = time.time()
                if self._last_exec_status_recv_ts is None:
                    _silent_secs = _now - self._exec_status_watch_start_ts
                else:
                    _silent_secs = _now - self._last_exec_status_recv_ts
                if _silent_secs >= 90.0 and (not self._exec_status_timeout_logged):
                    self.business_logger.warning(
                        f"[ExecStatus] 已过90s未收到ExecStatus（静默时长={_silent_secs:.1f}s）"
                    )
                    self._exec_status_timeout_logged = True
            except Exception:
                pass

            msg = BayScanMsg()
            msg.header = Header()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.bay_no = self.current_gantry_position_msg.bay_no
            msg.gantry_pos = self.current_gantry_position_msg.gantry_pos
            msg.block = self.current_gantry_position_msg.block
            msg.bay_size = self.current_gantry_position_msg.bay_size

            # 先处理 top 高度（这个你现在是 yard 级别的，可以保留）
            top_h = float(getattr(self, "_yard_top_height", 17.6))
            msg.top_object_height = top_h
            msg.adjacent_top_object_height = top_h

            # ---------- ① 换贝清空逻辑：优先级最高 ----------
            if self.need_clear_bay_profile:
                msg.bay_profile = []
                for i in range(1, 7):
                    slot = SlotScanMsg()
                    slot.row_index = i
                    slot.state = 0
                    slot.container_pos = [0.0, 0.0, 0.0]
                    msg.bay_profile.append(slot)

                    show.append(-1)
                    show2.append(-1)
                    show3.append(-1)

                # 只清一次
                self.need_clear_bay_profile = False

                # print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [Node] 换贝清空: 高度列表={show}")
                print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [节点] 换贝清空: 高度列表={show}")  # 英文日志替换为中文
                # print("换贝清空", show2)
                # print("换贝清空", show3)
                self._last_logged_rows = {} # 重置记录

                msg.seven_tier_alarm = self.seven_det
                self.BayScan_publisher.publish(msg)
                self.last_msg = msg
                #self.logger.debug(f"发送堆场扫描结果 (清空贝位) \n{msg}")
                return

            # ---------- 正常 final_process 流程 ----------
            result = self.final_process()
            # 新增：>20m -> <=20m 瞬间，优先发布当时缓存快照，保证与状态报告一致
            try:
                if getattr(self, "_force_publish_on_drop20", False):
                    _snap = getattr(self, "_force_publish_rows_snapshot", {})
                    if isinstance(_snap, dict) and len(_snap) > 0:
                        # 原逻辑（注释保留）：result = self.final_process()
                        result = copy.deepcopy(_snap)
                        self.business_logger.info("[发布] 吊具低于20m瞬间发送最后一次扫描结果")
                    # 一次性消费，避免重复强制发布
                    self._force_publish_on_drop20 = False
                    self._force_publish_rows_snapshot = {}
            except Exception:
                # 兜底：异常也要清掉标志，避免卡死在强制发布态
                self._force_publish_on_drop20 = False
                self._force_publish_rows_snapshot = {}
            if len(result) == 0:
                #self.logger.warning("未检测到目标")
                return
            
            # 只有当结果发生变化时才输出日志
            self._check_and_log_updates(result)

            for i in range(1, 7):
                src_key = str(i)
                slot = SlotScanMsg()
                slot.row_index = i
                info = result.get(src_key)

                if not info:
                    slot.state = 0
                    msg.bay_profile.append(slot)
                    show.append(-1)
                    show2.append(-1)
                    show3.append(-1)
                    slot.container_pos = [
                        0.0,
                        0.0,
                        0.0,
                    ]
                    continue

                slot.state = 1
                h = float(info.get("height", 0.0))
                slot.container_size = str(info.get("size", ""))
                slot.target_object_height = max(h, 0.0)
                # 与服务端保持一致：floor((h + 0.2) / 2.6)
                if np.isfinite(h) and h > 0:
                    slot.tier = int(np.floor((h + 0.2) / 2.6))
                else:
                    slot.tier = 0
                lh = info.get("left_height")
                slot.adjacent_left_object_height = float(lh) if lh is not None else 17.6
                rh = info.get("right_height")
                slot.adjacent_left_object_height = float(rh) if rh is not None else 17.6

                slot.container_pos = [
                    float(info.get("gantry_direction_pos", 0.0)),
                    float(info.get("trolley_direction_pos", 0.0)),
                    h,
                ]

                msg.bay_profile.append(slot)
                show.append(h)
                show2.append(float(info.get("trolley_direction_pos", -1)))
                show3.append(float(info.get("gantry_direction_pos", -1)))
            # print(show)
            # print(show2)
            # print(show3)

            msg.seven_tier_alarm = self.seven_det

            self.BayScan_publisher.publish(msg)
            self.last_msg = msg

        except Exception as e:
            err_msg = f"exception: {e} \ntraceback: {traceback.format_exc()}"
            self.logger.error(err_msg)
            self.business_logger.error(err_msg)

    def _merge_row_keep_old_if_none(self, old_row: dict, new_row: dict) -> dict:
        """
        用 new_row 更新 old_row，但 new_row 里任何字段为 None 时不覆盖 old_row。
        """
        if not isinstance(old_row, dict):
            old_row = {}
        if not isinstance(new_row, dict):
            return old_row

        out = old_row.copy()

        for k, v in new_row.items():
            if v is None:
                continue
            out[k] = v

        return out

    def final_process(self):
        if not self.stack_scan_service_map:
            # --- 新增：仅在服务状态变化时输出日志，防止刷屏 ---
            if not self._error_log_states.get("no_sensor_service"):
                warn_msg = "没有可用的传感器服务"
                self.logger.warning(warn_msg)
                self.business_logger.warning(warn_msg)
                self._error_log_states["no_sensor_service"] = True
            return {}
        
        # 成功获取服务，重置标志位
        if self._error_log_states.get("no_sensor_service"):
            info_msg = "传感器服务已恢复正常"
            self.logger.info(info_msg)
            self.business_logger.info(info_msg)
            self._error_log_states["no_sensor_service"] = False
        # --------------------------------------------

        # 1) 拉各相机最新的堆扫 rows
        result_rows_list = []
        for key, service in self.stack_scan_service_map.items():
            res = service.get_result()
            sid = int(res.get("session_id", 0))
            rows = dict(res.get("rows", {}))

            # 会话切换：这一帧直接不输出，等下一帧
            if sid != self.current_session_id_map.get(key, -1):
                self.current_session_id_map[key] = sid
                return {}

            result_rows_list.append(rows)

        # 2) 堆扫融合（当前帧）
        fused_now = self._fuse_results(result_rows_list)
        # 2.1 如果本帧有新的堆扫结果，用它来刷新“历史堆扫视图”
        if fused_now:
            # 先处理 0 排高度（yard 顶高）
            row0 = fused_now.get("0")
            if row0 is not None:
                try:
                    h0 = float(row0.get("height", self._yard_top_height))
                    self._yard_top_height = h0
                except Exception:
                    pass  # 异常就保持原值

            # 把 1~6 排写进 _fused_rows_state，作为“累计堆扫状态”,如果是None不要替换原来的值
            for k, v in fused_now.items():
                if k == "0":
                    continue
                old = self._fused_rows_state.get(k, {})
                self._fused_rows_state[k] = self._merge_row_keep_old_if_none(old, v)

        # 2.2 兜底：如果历史堆扫视图也是空的，说明压根没扫到过 → 返回空
        if not self._fused_rows_state:
            return {}

        # 3) 以“累计堆扫视图”为基准，与 PLC 做融合
        scan_view = copy.deepcopy(self._fused_rows_state)

        if getattr(self, "_plc_hoist_over_20", False):
            # 吊具 >20m：正常堆扫阶段 → 堆扫为主，按 _sync_plc_from_heap 规则与 PLC 对齐
            # 新增：一旦回到 >20m 扫描阶段，解除“持续隐藏”，允许后续扫描恢复显示
            self._hidden_rows_until_scan.clear()
            self._sync_plc_from_heap(scan_view)
        else:
            # 吊具 ≤20m：不再 input 新堆扫，但继续在历史堆扫视图上用 PLC 覆盖高度 + 小车位置
            scan_view = self._merge_plc_override(scan_view)

            # 新增：持续隐藏生效——每帧都从输出视图移除隐藏排，避免回显
            for _r in getattr(self, "_hidden_rows_until_scan", set()):
                scan_view.pop(str(int(_r)), None)

            # 新增：仅删除“当前抓箱对应排”，避免误删其他排
            target_row = getattr(self, "_last_plc_row_for_exec", None)
            # 新增：必须是“抓箱锁变化”才允许删排，放箱不删
            if self._lock_changed_in_cycle and self._close_lock_changed_in_cycle and target_row in (1, 2, 3, 4, 5, 6):
                plc_info = self.plc_row_state.get(int(target_row), {})
                if isinstance(plc_info, dict) and plc_info.get("hoist_height_source") == "grab_no_exec_before_close":
                    # 新增：删当前输出视图 + 删历史视图 + 加入持续隐藏集合，直到 >20m 才解除
                    scan_view.pop(str(int(target_row)), None)
                    self._fused_rows_state.pop(str(int(target_row)), None)
                    self._hidden_rows_until_scan.add(int(target_row))
                    # 新增：最小改动——同步清理各相机服务侧该排缓存，避免旧值回流再次参与融合
                    try:
                        for _svc in self.stack_scan_service_map.values():
                            # _svc.drop_row_cache(int(target_row))  # 原无调用（注释保留）
                            _svc.drop_row_cache(int(target_row))  # 新增：删除服务侧对应排缓存
                    except Exception:
                        pass
            # 新增：一次性消费锁变化标志，避免后续帧重复使用旧事件
            self._lock_changed_in_cycle = False
            self._close_lock_changed_in_cycle = False
            service._reset_event.set()
        # 4) 缓存一份输出状态并返回
        self._output_rows_state = copy.deepcopy(scan_view)
        return scan_view


    def _fuse_results(self, result_rows_list):
        if not result_rows_list:
            return {}

        # 只取 dict 路
        rows_list = [r for r in result_rows_list if isinstance(r, dict)]
        if not rows_list:
            return {}

        # 你目前是两路，这里按两路写
        r0 = rows_list[0]
        r1 = rows_list[1] if len(rows_list) > 1 else {}

        # 允许的排号（0~6）
        valid_keys = {str(i) for i in range(0, 7)}

        # 以“两个字典的 key 并集”为融合对象，再过滤到 0~6
        all_keys = (set(r0.keys()) | set(r1.keys())) & valid_keys

        fused = {}
        DIFF_TH = 0.5
        # 新增：单20尺箱（size=20/20f）放宽融合差值阈值
        DIFF_TH_SINGLE_20 = 1.5

        # 小工具：写入冲突日志
        def log_conflict(reason: str, k: str, **fields):
            """
            reason: 冲突原因，例如 "size_mismatch" / "value_not_float" / "diff_too_large" ...
            k:      行号字符串，如 "1" ~ "6" 或 "0"
            fields: 附加信息，例如 cam0_size、cam1_size、field、cam0_val、cam1_val 等
            """
            try:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                extra = " ".join(f"{name}={value}" for name, value in fields.items())
                line = f"{ts} [fuse][row={k}] {reason}"
                if extra:
                    line += " | " + extra


                
                # --- 优化：改用业务日志器记录，长期持有句柄，性能更优 ---
                self.business_logger.warning(f"[融合][第{k}排] {reason} | {extra}")

                # --- 优化：仅在冲突状态变化时打印 warning 到控制台，防止刷屏 ---
                err_key = f"fuse_conflict_{k}_{reason}"
                if not self._error_log_states.get(err_key):
                    self.logger.warning(line)
                    self._error_log_states[err_key] = True
                # ---------------------------------------------------------

            except Exception:
                err_msg = f"[fuse] 写入融合冲突日志失败: {traceback.format_exc()}"
                self.logger.error(err_msg)
                self.business_logger.error(err_msg)

        def merge_two_infos(k, a, b):
            """
            k: 行号字符串
            a: cam0 的该行 dict
            b: cam1 的该行 dict

            返回:
              - dict: 融合成功
              - None: 这一排有冲突 / 异常，本排跳过，不更新
            """
            # --- 新增：记录本排融合的决策原因 ---
            reason_list = []
            # ----------------------------------

            # 1) size 检查：两路都有该行才比
            sa = a.get("size", None)
            sb = b.get("size", None)
            if sa not in (None, "", "None") and sb not in (None, "", "None"):
                if str(sa) != str(sb):
                    # 尺寸不一致：记录冲突日志
                    log_conflict(
                        "size_mismatch",
                        k,
                        cam0_size=sa,
                        cam1_size=sb,
                    )
                    # 这一排直接跳过，不更新
                    return None
            
            out = {}
            # size 已一致（或有一路缺），统一取非空的那个
            out["size"] = sa if sa not in (None, "", "None") else sb
            if sa and sb and sa == sb:
                reason_list.append(f"size match({sa})")
            elif sa:
                reason_list.append(f"size from cam0({sa})")
            elif sb:
                reason_list.append(f"size from cam1({sb})")

            # 2) 按字段融合
            num_keys = [
                "gantry_direction_pos",
                "trolley_direction_pos",
                "height",
                "left_height",
                "right_height",
                "conflict_state",
                "conflict_height",
            ]

            for key in num_keys:
                va = a.get(key, None)
                vb = b.get(key, None)

                # ====== (A) conflict_state：离散融合 ======
                if key == "conflict_state":
                    # 两路都没给：默认正常
                    if va is None and vb is None:
                        out[key] = 1
                        continue

                    # 只有一路：取那一路（只允许 1/2）
                    if va is None and vb is not None:
                        out[key] = 2 if int(vb) == 2 else 1
                        reason_list.append(f"conflict_state from cam1({out[key]})")
                        continue
                    if vb is None and va is not None:
                        out[key] = 2 if int(va) == 2 else 1
                        reason_list.append(f"conflict_state from cam0({out[key]})")
                        continue

                    # 两路都有：任意一路=2 或 不一致 => 2，否则 1
                    s0 = 2 if int(va) == 2 else 1
                    s1 = 2 if int(vb) == 2 else 1
                    out[key] = 2 if (s0 == 2 or s1 == 2 or s0 != s1) else 1
                    if out[key] == 2:
                        reason_list.append(f"conflict detected(cam0={s0}, cam1={s1})")
                    continue

                # ====== (B) conflict_height：跟随 conflict_state ======
                if key == "conflict_height":
                    st = int(out.get("conflict_state", 1))

                    if st == 1:
                        out[key] = None
                        continue

                    # st==2：两路取最大有效高度（都 None 就 None）
                    h0 = None
                    h1 = None
                    try:
                        if va is not None:
                            h0 = float(va)
                            if not np.isfinite(h0):
                                h0 = None
                    except Exception:
                        h0 = None

                    try:
                        if vb is not None:
                            h1 = float(vb)
                            if not np.isfinite(h1):
                                h1 = None
                    except Exception:
                        h1 = None

                    if h0 is None and h1 is None:
                        out[key] = None
                    elif h0 is None:
                        out[key] = h1
                        reason_list.append("conflict_h from cam1")
                    elif h1 is None:
                        out[key] = h0
                        reason_list.append("conflict_h from cam0")
                    else:
                        out[key] = max(h0, h1)
                        reason_list.append(f"conflict_h max({h0:.2f}, {h1:.2f})")
                    continue

                # row=0, height 特殊处理：取两路最大值（保持你之前的逻辑）
                if k == "0" and key == "height":
                    if va is None and vb is None:
                        out[key] = None
                        continue
                    if va is None:
                        out[key] = float(vb)
                        reason_list.append("row0_h from cam1")
                        continue
                    if vb is None:
                        out[key] = float(va)
                        reason_list.append("row0_h from cam0")
                        continue
                    try:
                        fa, fb = float(va), float(vb)
                    except Exception:
                        # 数值异常：记录冲突原因
                        log_conflict(
                            "row0_height_value_not_float",
                            k,
                            field=key,
                            cam0_val=va,
                            cam1_val=vb,
                        )
                        # 这一排跳过
                        return None
                    out[key] = max(fa, fb)
                    reason_list.append(f"row0_h max({fa:.2f}, {fb:.2f})")
                    continue

                # 两路都 None
                if va is None and vb is None:
                    out[key] = None
                    continue

                # 只有一路有值
                if va is None and vb is not None:
                    out[key] = float(vb)
                    if key == "height":
                        reason_list.append(f"h from cam1({out[key]:.2f})")
                    continue
                if vb is None and va is not None:
                    out[key] = float(va)
                    if key == "height":
                        reason_list.append(f"h from cam0({out[key]:.2f})")
                    continue

                # 两路都有值：先判断差距
                try:
                    fa, fb = float(va), float(vb)
                except Exception:
                    # 万一出现不可转 float 的怪值，本排直接跳过
                    log_conflict(
                        "value_not_float",
                        k,
                        field=key,
                        cam0_val=va,
                        cam1_val=vb,
                    )
                    return None

                # 小车/大车方向位置 0 vs 非0 特判，是为了五层和六层的特判
                if key in ("gantry_direction_pos", "trolley_direction_pos"):
                    # 你这边约定：0 表示“没有位置 / 无效”，非 0 为有效
                    is_a_zero = (abs(fa) < 1e-6)
                    is_b_zero = (abs(fb) < 1e-6)

                    # 一路是 0，一路非 0 → 直接取非 0 的那一路，不再走差值判断
                    if is_a_zero and not is_b_zero:
                        out[key] = fb
                        if key == "trolley_direction_pos":
                            reason_list.append("trolley_pos from cam1(cam0 is 0)")
                        continue
                    if is_b_zero and not is_a_zero:
                        out[key] = fa
                        if key == "trolley_direction_pos":
                            reason_list.append("trolley_pos from cam0(cam1 is 0)")
                        continue

                diff = abs(fa - fb)
                # 新增：按排动态阈值，单20尺用 1.5，其他保持 0.5
                # 原逻辑（注释保留）：if diff <= DIFF_TH:
                row_diff_th = DIFF_TH
                try:
                    _sa = str(sa).strip().lower() if sa is not None else ""
                    _sb = str(sb).strip().lower() if sb is not None else ""
                    if _sa in ("20", "20f") or _sb in ("20", "20f"):
                        row_diff_th = DIFF_TH_SINGLE_20
                except Exception:
                    row_diff_th = DIFF_TH
                if diff <= row_diff_th:
                    out[key] = 0.5 * (fa + fb)
                    if key == "height":
                        reason_list.append(f"h avg(diff={diff:.3f})")
                else:
                    # 差距过大：这一排跳过，不影响其他排
                    log_conflict(
                        "diff_too_large",
                        k,
                        field=key,
                        cam0=fa,
                        cam1=fb,
                        diff=f"{diff:.3f}",
                        threshold=f"{row_diff_th:.3f}",
                    )
                    return None
            
            # 拼接最终原因
            out["fuse_reason"] = " | ".join(reason_list)
            return out

        # 逐排融合
        for k in sorted(all_keys, key=lambda x: int(x)):
            a = r0.get(k, None)
            b = r1.get(k, None)

            # 只有一路有该行：直接用那一路
            if a is not None and b is None:
                fused[k] = copy.deepcopy(a)
                fused[k]["fuse_reason"] = "仅相机0数据"
                continue
            if b is not None and a is None:
                fused[k] = copy.deepcopy(b)
                fused[k]["fuse_reason"] = "仅相机1数据"
                continue
            if a is None and b is None:
                continue

            # 两路都有该行：走融合；如果这一排冲突，就跳过该排
            merged = merge_two_infos(k, a, b)
            if merged is None:
                # 本排有问题，不更新这一排，保持上一帧的值
                continue
            
            # --- 新增：融合成功，重置该排的所有可能冲突标志位，以便下次发生时再次记录 ---
            for reason in ["size_mismatch", "value_not_float", "diff_too_large", "row0_height_value_not_float"]:
                self._error_log_states[f"fuse_conflict_{k}_{reason}"] = False
            # -------------------------------------------------------------------

            fused[k] = merged

        return fused

    def destroy_node(self):
        try:
            for stack_scan_service in self.stack_scan_service_map.values():
                stack_scan_service._input_queue.close()
                stack_scan_service._input_queue.cancel_join_thread()
                stack_scan_service.close()
        except:
            pass
        super().destroy_node()


def run_single_node(args=None):
    from rclpy.executors import ExternalShutdownException
    from rclpy import node

    rclpy.init(args=args)
    logger = node.get_logger("bay_scanning_node")
    bay_scanning_node = AlglStackScanNode()

    from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor

    executor = CustomMultiThreadedExecutor(num_threads=16)
    executor.add_node(bay_scanning_node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        # print("Caught KeyboardInterrupt, shutting down nodes...")
        print("捕获到键盘中断信号，正在关闭节点...")  # 英文日志替换为中文
    except ExternalShutdownException:
        print("外部请求节点关闭，正常退出")
    except Exception as e:
        # logger.error(f"bay_scanning_node异常退出, Exception: {e} \n StackTrace: {traceback.format_exc()}")
        logger.error(f"堆场扫描节点异常退出, 异常信息: {e} \n 堆栈跟踪: {traceback.format_exc()}")  # 英文日志替换为中文
    finally:
        bay_scanning_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
