from enum import IntEnum
from typing import Optional
import copy
from rtg_common_package.data_objects.api_msg import (
    ApiMsg,
    CurrentAction,
    MonitorConfirm,
    StopRtg,
    WorkArea,
    WorkMode,
)
from rtg_common_package.data_objects.enums.rtg_enum import RtgActionStatusEnum, RtgMoveStepEnum
from algorithms_package.algl_utils.config_util import get_algl_config, get_algorithm_package_name
from algorithms_package.configs.algl_config_base import FitterConfig, ControllerConfig, MainPkgConfig

class WorkFlowStatusEnum(IntEnum):
    IDLE = 1
    RUNNING = 2
    PAUSED = 3
    SUCCESS = 4
    FAILED = 5

class RtgWorkFlowContext:
    def __init__(self):
        self.current_action: Optional[CurrentAction] = None
        self.next_action: Optional[CurrentAction] = None
        self.status: WorkFlowStatusEnum = WorkFlowStatusEnum.IDLE
        self.stop_mode: StopRtg = StopRtg(stopMode=1)
        self.work_mode: WorkMode = WorkMode.Create_default()
        self.work_area: WorkArea = WorkArea.Create_default()
        self.action_status: Optional[RtgActionStatusEnum] = None
        self.monitor_confirm: Optional[MonitorConfirm] = None
        self.confirm_flag: bool = False
        self.stop_flag: bool = True
        self.move_step: Optional[RtgMoveStepEnum] = None
        self.auto_steering_flag: bool = False
        self.alignment_state: int = 0 # 对位状态 0=不在对位中 1=对位中 2=到位 3=失败
        self.main_pkg_config: MainPkgConfig = get_algl_config()
        # 自动对排位用的目标位置
        self.alignment_row_pos: list[float] = self.main_pkg_config.ALIGNMENT_ROW_POS # 自动对位标准位置
        # 标准排位中心位置
        self.standard_row_pos: list[float] = self.main_pkg_config.STANDAR_ROW_POS # 自动对位标准位置
        # 上一次放箱小车位置
        self.last_row_pos: list[float] = copy.deepcopy(self.standard_row_pos) # 自动对位标准位置        self.hoist_vel_max = self.main_pkg_config.HOIST_VEL_MAX
        self.trolley_vel_max = self.main_pkg_config.TROLLEY_VEL_MAX
        self.gantry_vel_max = self.main_pkg_config.GANTRY_VEL_MAX
        self.gantry_acc_max = self.main_pkg_config.GANTRY_ACC_MAX
        self.hoist_top_stop_height = self.main_pkg_config.HOIST_TOP_STOP_HEIGHT # 上停止位，654特定参数
        self.stack_truck_edge = 3.0     
        self.trolley_balance_pos = 9.24 # 龙门平衡位置，带箱子动大车位置
        self.skew_zero_pos = self.main_pkg_config.SKEW_POS_ZERO
        