import time
from typing import Generic, Optional, TypeVar
import uuid

from pydantic import BaseModel, Field
from regex import F

from .enums.api_enum import ApiMsgNameEnum
from .enums.rtg_enum import WorkStateEnum

T = TypeVar("T")


class ApiMsg(BaseModel, Generic[T]):
    """
    消息模型
    """

    msg_uid: str
    """
    消息序号，不重复的字符串作为唯一标识
    """

    msg_name: ApiMsgNameEnum
    """
    消息名称
    """

    sender: str
    """
    发送方
    """

    timestamp: int
    """
    时间戳，单位毫秒
    """

    receiver: Optional[str] = None
    """
    接收方
    """

    crane_id: str = Field(alias="craneId")
    """
    设备号
    """

    data: Optional[T] = None
    """
    消息数据，可以是任意类型，可为空
    """

    model_config = {"populate_by_name": True}  # 允许通过别名或原字段均可填充

    @classmethod
    def create_default_send(
        cls,
        msg_name: ApiMsgNameEnum,
        sender: str,
        receiver: str,
        crane_id: str,
        data: Optional[T],
    ) -> "ApiMsg[T]":
        obj = cls(
            msg_uid=str(uuid.uuid1()),
            msg_name=msg_name,
            sender=sender,
            timestamp=int(time.time() * 1000),
            receiver=receiver,
            crane_id=crane_id,  # type: ignore
            data=data,
        )

        return obj


# region 主控广播消息


class PlcRtgStatus(BaseModel):
    """
    MC001 设备状态
    """

    agss1: int
    """
    单点激光与滑触线距离（左侧）
    """

    agss2: int
    """
    单点激光与滑触线距离（右侧）
    """

    plc_connect: bool
    """
    PLC连接正常
    """

    no_estop: bool
    """
    无紧停
    """

    spreader_lock: bool
    """
    吊具闭锁
    """

    spreader_unlock: bool
    """
    吊具开锁
    """

    spreader_20f: bool
    """
    吊具20尺
    """

    spreader_40f: bool
    """
    吊具40尺
    """

    spreader_45f: bool
    """
    吊具45尺
    """

    spreader_landed: bool
    """
    着箱信号
    """

    spreader_pump_on_state: int
    """
    吊具泵合 0=关 1=1号泵开 2=二号泵开 3=全开
    """

    spreader_home: int
    """
    吊具回零
    """

    spreader_weight: float
    """
    吊具称重，单位吨
    """

    ctrl_on_state: int = Field(alias="ctr_on_state")
    """
    控制合状态
    """

    ctrl_mode_local: bool = Field(alias="ctr_mod_local")
    """
    控制模式本地
    """

    ctrl_mode_remote: bool = Field(alias="ctr_mod_remote")
    """
    控制模式远程
    """

    ctrl_mode_manual: bool = Field(alias="ctr_mod_manual")
    """
    控制模式手动
    """

    ctrl_mode_auto: bool = Field(alias="ctr_mod_auto")
    """
    控制模式自动
    """

    ros_connect_state: bool
    """
    被操作台连接
    """

    gantry_velocity_1: float
    """
    大车1速度 m/s
    """

    gantry_velocity_2: float
    """
    大车2速度 m/s
    """

    gantry_velocity_3: float
    """
    大车3速度 m/s
    """

    gantry_velocity_4: float
    """
    大车4速度 m/s
    """

    gantry_pos: float
    """
    大车位置
    """

    joystick_gantry_fb: int
    """
    手柄给定大车速度
    """

    joystick_trolley_fb: int
    """
    手柄给定小车速度
    """

    joystick_hoist_fb: int
    """
    手柄给定起升速度
    """

    trolley_pos: float
    """
    小车位置
    """

    trolley_velocity: float
    """
    小车速度 m/s
    """

    hoist_height: float
    """
    起升高度
    """

    hoist_velocity: float
    """
    起升速度
    """

    left_crane_state: int
    """
    左侧相邻设备状态 0=无设备 1=有设备 2=有设备但位置异常
    """

    left_crane_gantry_pos: float = 0.0
    """
    左侧相邻设备大车位置
    """

    left_crane_gantry_velocity: float = 0.0
    """
    左侧相邻设备大车速度 m/s
    """

    right_crane_state: int
    """
    右侧相邻设备状态 0=无设备 1=有设备 2=有设备但位置异常
    """

    right_crane_gantry_pos: float = 0.0
    """
    右侧相邻设备大车位置
    """

    right_crane_gantry_velocity: float = 0.0
    """
    右侧相邻设备大车速度 m/s
    """

    trolley_anchor_state: int
    """
    小车锚定状态 0=未锚定 1=锚定中 2=已锚定
    """

    spreader_skew_right: bool
    """
    吊具右旋信号反馈
    """

    spreader_skew_left: bool
    """
    吊具左旋信号反馈
    """

    spreader20ft_cmd: bool
    """
    吊具20尺命令反馈
    """

    spreader40ft_cmd: bool
    """
    吊具40尺命令反馈
    """

    spreader45ft_cmd: bool
    """
    吊具45尺命令反馈
    """

    spreader_rope_loose: bool
    """
    吊具松绳
    """

    flipper_left_down: bool
    """
    吊具左导板下
    """

    flipper_right_down: bool
    """
    吊具右导板下
    """

    over_load_fb: bool
    """
    超重
    """

    wheelAt0: bool
    """
    轮胎0度转向
    """

    wheelAt90: bool
    """
    轮胎90度转向
    """

    wheelAt16: bool
    """
    轮胎16度转向
    """

    wheelAtPark: bool
    """
    轮胎PARK位转向
    """

    wheel_locked: bool
    """
    轮胎锁定
    """

    wheel_unlocked: bool
    """
    轮胎解锁
    """

    wheelPump1On: bool
    """
    转向泵1开反馈
    """

    wheelPump2On: bool
    """
    转向泵2开反馈
    """

    wheelPumpOff: bool
    """
    转向泵关反馈
    """

    wheelTurnAutoFb: bool
    """
    自动转向反馈
    """

    wheelTurnManualFb: bool
    """
    手动转向反馈
    """

    laser1_fault: bool
    """
    单点激光器1故障
    """

    laser2_fault: bool
    """
    单点激光器2故障
    """

    laser3_fault: bool
    """
    单点激光器3故障
    """

    laser4_fault: bool
    """
    单点激光器4故障
    """

    laser5_fault: bool
    """
    单点激光器5故障
    """

    laser6_fault: bool
    """
    单点激光器6故障
    """

    laser7_fault: bool
    """
    单点激光器7故障
    """

    laser8_fault: bool
    """
    单点激光器8故障
    """

    laser1_height: int
    """
    单点激光器1高度
    """

    laser2_height: int
    """
    单点激光器2高度
    """

    laser3_height: int
    """
    单点激光器3高度
    """

    laser4_height: int
    """
    单点激光器4高度
    """

    laser5_height: int
    """
    单点激光器5高度
    """

    laser6_height: int
    """
    单点激光器6高度
    """

    laser7_height: int
    """
    单点激光器7高度
    """

    laser8_height: int
    """
    单点激光器8高度
    """

    auto_anti_sway: bool
    """
    在手动模式下是否开启自动防摇
    """

    gantry_move_assist: bool
    """
    在手动模式下是否大车移动纠偏辅助
    """

    aptt_gsd: bool
    """
    滑触线防撞 - 为true时大车限速10%
    """

    general_bypass_fb: bool
    """
    通用旁路（大车限速20%）
    """

    human_bypass_fb: bool
    """
    人员检测旁路（大车限速10%）暂时弃用
    """

    agss_left_gsd: bool = False
    """
    agss过近 大车左减速 20%
    """

    agss_right_gsd: bool = False
    """
    agss过近 大车右减速 20%
    """

    aptt_gsd: bool = False
    """
    取电小车两端限速，大车限速10%
    """

    general_bypass_fb: bool = False
    """
    通用旁路，大车限速20% 
    """

    speed_limit: bool = False
    """
    远控限速按钮，大车限速20%
    """

    spreader_not_top_limit: bool = False
    """
    起升不在上停止 or 小车不在停车位 大车限速10%
    """

    bypassAtlFb: bool = False
    """
    防吊起旁路
    """

    bypassJackSetFb: bool = False
    """
    千斤顶旁路反馈
    """

    bypassLandingFb: bool = False
    """
    着箱旁路反馈
    """

    bypassLsFb: bool = False
    """
    限位旁路反馈
    """

    bypassOverHeightFb: bool = False
    """
    过高旁路
    """

    bypassOverLoadFb: bool = False
    """
    超重旁路
    """

    bypassSpreaderFb: bool = False
    """
    吊具旁路
    """

    gantryRunPermitLeft: bool = True
    """大車向左允許 true=允許 false=禁止"""

    gantryRunPermitRight: bool = True
    """大車向右允許 true=允許 false=禁止"""

    trolleyRunPermitForward: bool = True
    """小車向前允許 true=允許 false=禁止"""

    trolleyRunPermitBackward: bool = True
    """小車向後允許 true=允許 false=禁止"""

    hoistRunPermitUp: bool = True
    """起升向上允許 true=允許 false=禁止"""

    hoistRunPermitDown: bool = True
    """起升向下允許 true=允許 false=禁止"""

    skewPos: int

# endregion

# region 主控到控制消息


class RtgAction(BaseModel):
    """
    MC101 发送动作任务Action
    """

    currentAction: "CurrentAction"
    """
    当前动作信息
    """


class CurrentAction(BaseModel):
    """
    当前action的信息
    """

    task_id: Optional[str] = None
    """
    关联任务号，无任务时为空
    """

    action_index: int
    """
    动作序号，同一任务序号从1递增，新任务从1重新递增。当task_id或actionIndex变化时，即认为新指令或指令更新
    """

    action_type: int
    """
    动作类型，1=park 2=抓箱 3=放箱
    """

    target_object_type: int
    """
    作业对象，0=空 1=集装箱 2=舱盖板 3=其他
    """

    target_position: "WorkPosition"
    """
    目标位置
    """

    action_mode: str
    """
    自动化模式，auto=全自动 semiAuto=半自动 manual=手动 supervise=监控自动
    """

    spreader_size: str
    """
    "20f"-20尺集装箱,"40f"-40尺集装箱,"D20f"-双20,"45f"-45尺集装箱
    """

    object_height: float
    """
    箱高或其他作业对象高度，米
    """

    supervise_wait_height: float
    """
    监控等待高度，米
    """

    truck_safety_height: float
    """
    集卡道安全高度，米
    """

    stack_safety_height: float
    """
    箱区安全高度，米
    """

    profile: Optional[list[float]] = None
    """
    堆场各排高度理论值
    """

    move_type: Optional[str] = None
    """
        tos 作业类型LOAD, DSCH, PARK("PARK"), RECV("RECV"), DELIVER("DELIVER"), SBLOCK("SBLOCK"), MOVE_IN("MOVE_IN"), MOVE_OUT("MOVE_OUT"),  SHUFFLE("SHUFFLE")
        可能为空
    """

    truck_type: Optional[str] = None
    """
    车辆类型，ITK内集卡，OTK外集卡，AIV无人车
    """

    container_info: Optional["ContainerInfo"] = None
    """
    集装箱信息
    """

    max_repeat_landing_times: Optional[int] = None
    """
    最大重复着箱次数(不包括第一次)，
    """


class WorkPosition(BaseModel):
    """
    作业位置
    """

    gantry_pos: float
    """
    标准位置大车坐标，单位米
    """

    trolley_pos: float
    """
    标准位置小车坐标，单位米
    """

    hoist_height: float
    """
    起升高度，单位米
    """

    position_type: int
    """
    作业位置类型，1=箱区 2=集卡 3=集卡等待位
    """

    block: str
    """
    堆场号
    """

    bay_no: str
    """
    贝位号
    """

    row_no: Optional[str] = None
    """
    排位号或车道号
    """

    row_index: Optional[int] = None
    """
    第几排，从1开始。针对箱区位置类型
    """

    bay_size: int
    """
    贝位作业尺寸
    """

    tier_no: Optional[str] = None
    """
    层高
    """

    truck_pos: Optional[str] = None
    """
    集卡作业位置，front=前 center=中 rear=后
    """

    truck_type: Optional[str] = None
    """
    车辆类型，ITK内集卡，OTK外集卡，AIV无人车
    """


class ContainerInfo(BaseModel):
    """
    集装箱信息
    """

    cntr_no: str
    """
    箱号
    """

    cntr_iso: str
    """
    ISO
    """

    size: str
    """
    尺寸，"20f"-20尺集装箱,"40f"-40尺集装箱,"D20f"-双20,"45f"-45尺集装箱
    """

    type: int
    """
    箱类型 0=普通箱 1=冷藏箱 2=危险品箱 3=罐箱 4=开顶箱 5=框架箱 6=散货箱 99=其他
    """

    full_empty: str
    """
    full=重 empty=空
    """

    height: float
    """
    箱高，单位米
    """

    weight: float
    """
    标重，单位吨
    """


class StopRtg(BaseModel):
    """
    MC102 停止设备作业
    """

    stopMode: int
    """
    停止模式，1=急停 2=缓停
    """


class WorkMode(BaseModel):
    """
    MC104 设置作业模式
    """

    spreader_move_mode: int
    """
    吊具运动模式，0=大门框 1=小门框
    """

    gantry_move_supervise_mode: int
    """
    大车监控模式，0=全程监控 1=仅确认 2=不监控
    """

    otk_operation_mode: int
    """
    外集卡作业模式，0=手动 1=监控 2=自动
    """

    itk_operation_mode: int
    """
    内集卡作业模式，0=手动 1=监控 2=自动
    """

    # truck_safety_height: float
    # """
    # 车道安全高度，单位米
    # """

    # stack_safety_height: float
    # """
    # 箱区安全高度，单位米
    # """

    @classmethod
    def Create_default(cls) -> "WorkMode":
        """
        创建默认值
        """
        return cls(
            spreader_move_mode=0,
            gantry_move_supervise_mode=0,
            otk_operation_mode=1,
            itk_operation_mode=2,
            # truck_safety_height=7.0,
            # stack_safety_height=18.0,
        )


class WorkArea(BaseModel):
    """
    MC113 设置作业区域
    """

    blocks: str
    """
    作业区域覆盖的堆场号
    """

    work_area: list[float]
    """
    起始和结束大车位置
    """

    @classmethod
    def Create_default(cls) -> "WorkArea":
        """
        创建默认值
        """
        return cls(
            blocks="default",
            work_area=[0, 999.0],
        )


class ForceGuide(BaseModel):
    """
    MC114 强制集卡引导到位
    """

    task_id: Optional[str] = None
    """
    任务号
    """

    truck_id: str
    """
    集卡号
    """

    force_on_position: bool
    """
    是否强制到位
    """


class MonitorConfirm(BaseModel):
    """
    MC115 监控确认信号
    """

    task_id: Optional[str] = None
    """
    任务号
    """

    action_index: int
    """
    action序号
    """


class AutoAlignment(BaseModel):
    """
    MC116 自动对位
    """

    auto_alignment: int
    """
    1=对最近的贝位 2=对最近的列位
    """


# endregion

# region 控制到主控消息


class Heartbeat(BaseModel):
    """
    CT000 心跳
    """

    heartbeat: int
    """
    心跳1-9999
    """


class CmdSet(BaseModel):
    """
    CT001 单机控制指令
    """

    cmd: str
    """
    单机控制命令
    """

    value: object
    """
    命令参数
    """


class ActionStatus(BaseModel):
    """
    CT002 反馈action执行状态
    """

    task_id: Optional[str] = None
    """
    关联任务号，与下发action一致
    """

    action_index: int
    """
    动作序号，与下发action一致
    """

    err_msg: Optional[str] = None
    """
    错误消息
    """

    state: Optional[str] = None
    """
    状态：received=已接收,running=执行中，reject=拒绝，abort=终止，complete=完成
    """

    move_step: Optional[str] = None
    """
    动作步骤
    """

    confirm_flag: Optional[bool] = None
    """
    确认信号反馈
    """

    repeat_landing_times: int | None = 0
    """
    重复着箱次数
    """


class ModeSwitchRequest(BaseModel):
    """
    CT003 请求手自动模式切换
    """

    task_id: Optional[str] = None
    """
    关联任务号，与下发action一致
    """

    request_mode: str
    """
    请求切换模式：auto,manual,monitor
    """

    request_reason: str
    """
    请求原因
    """


class ControlModuleStatus(BaseModel):
    """
    CT004 反馈控制模块状态
    """

    spreader_move_mode: int
    """
    吊具运动模式，0=大门框 1=小门框
    """

    task_id: Optional[str] = None
    """
    同action
    """

    action_index: Optional[int] = None
    """
    同action
    """

    action_state: Optional[str] = None
    """
    同action
    """

    work_state: str
    """
    控制模块作业状态，normal=正常 debug=调试模式，不接受action但会输出控制信号 fault=系统故障,不可作业
    """

    work_area: Optional[list[float]] = None
    """
    工作区大车范围
    """

    block: str
    """
    堆场号
    """

    gantry_move_supervise_mode: int
    """
    大车监控模式，0=全程监控 1=仅确认 2=不监控
    """

    otk_operation_mode: int
    """
    外集卡作业模式，0=手动 1=监控 2=自动
    """

    itk_operation_mode: int
    """
    内集卡作业模式，0=手动 1=监控 2=自动
    """

    is_running_action: bool
    """
    是否在执行ACTION
    """

    is_running_auto_alignment: bool
    """
    是否在执行自动对位
    """

    alignment_type: int
    """
    对位类型 1=对贝位 2=对排位 不对位时=0
    """

    alignment_state: int
    """
    对位状态 1=对位中 2=到位 3=失败
    """

    is_running_auto_steering: bool
    """
    是否正在执行大车辅助纠偏
    """

    @classmethod
    def Create(cls, work_state: WorkStateEnum, work_mode: WorkMode, work_area: WorkArea) -> "ControlModuleStatus":
        return cls(
            spreader_move_mode=work_mode.spreader_move_mode,
            task_id=None,
            action_index=None,
            action_state=None,
            work_state=work_state.name,
            work_area=work_area.work_area,
            block="",
            gantry_move_supervise_mode=work_mode.gantry_move_supervise_mode,
            otk_operation_mode=work_mode.otk_operation_mode,
            itk_operation_mode=work_mode.itk_operation_mode,
            is_running_action=False,
            is_running_auto_alignment=False,
            alignment_type=0,
            alignment_state=0,
            is_running_auto_steering=False,
        )


class RtgCtException(BaseModel):
    """
    CT007 异常上报
    """

    exception_code: str
    """
    异常代码
    """

    detail: str
    """
    具体信息描述
    """

    happen_time: int
    """
    发生时间时间戳，单位毫秒
    """

    has_solved: bool
    """
    是否已解决
    """

    solve_time: int
    """
    解决时间时间戳，单位毫秒
    """


# endregion

# region 主控到感知消息


class QueryTruckLaneResult(BaseModel):
    """
    MC202 查询集卡车道识别结果
    """

    lane_id: str
    """
    若指定集卡道，返回车道上识别到的车号。否则返回所有车道识别结果
    """


class StartTruckRecognition(BaseModel):
    """
    MC203 开始集卡识别
    """

    task_id: str
    """
    任务号
    """

    target_truck_id: str
    """
    目标集卡号
    """

    lane_id: str
    """
    若指定集卡道，返回车道上识别到的车号。否则返回所有车道识别结果
    """


class EndTruckRecognition(BaseModel):
    """
    MC204 结束集卡识别
    """

    lane_id: str
    """
    若指定集卡道，返回车道上识别到的车号。否则返回所有车道识别结果
    """


class GuideMission(BaseModel):
    """
    MC301 发送引导任务
    """

    lane_id: str
    """
    车道号
    """

    pick_or_drop: int
    """
    抓放类型 1=抓 2=放
    """

    truck_id: str
    """
    集卡号
    """

    ignore_truck: bool
    """
    是否忽略集卡号进行引导
    """

    cntr_size: int
    """
    集装箱尺寸
    """

    truck_pos: str
    """
    作业位置
    """

    truck_type: str
    """
    集卡类型
    """


class EndGuideMission(BaseModel):
    """
    MC302 结束引导任务
    """

    lane_id: Optional[str] = None
    """
    车道号
    """


class QueryGuideStatus(BaseModel):
    """
    MC303 查询车道集卡引导状态
    """

    lane_id: str
    """
    车道号
    """


class QueryTruckContainerPosition(BaseModel):
    """
    MC304 查询集卡和集装箱位置
    """

    lane_id: str
    """
    车道号
    """


class AreaSafetyConfig(BaseModel):
    """
    MC306 安全检测设置
    """

    area_code: int
    """
    区域编号 1=大车前左 2=大车前右 3=大车后左 4=大车后右 （电气房侧面向动力房侧）5=集卡车道 6=箱区
    """

    zone_1_area: list[float]
    """
    远处区域多边形顶点坐标列表（以大车传感器为原点）
    """

    zone_2_area: list[float]
    """
    近处区域多边形顶点坐标列表（以大车传感器为原点）
    """


class TaskInfo(BaseModel):
    """MC310 发送任务的箱号和车号，辅助感知检测 
        在任务开始，任务结束和心跳恢复后发送 """
    
    task_id: Optional[str] = None	
    "任务号，无任务时为空"

    container_id: Optional[str] = None	
    """目标箱号，无任务时为空"""

    truck_id: Optional[str] = None	
    """目标集卡号，无任务时为空"""


# endregion

# region 感知到主控消息


class RecognizeResult(BaseModel):
    """
    识别结果
    """

    item: str
    """
    识别项名称
    """

    state: int
    """
    状态，0=未识别，1=已识别，2=识别异常
    """

    confident: float
    """
    置信度百分比
    """

    result: str
    """
    识别结果
    """

    images: list["ImageData"]
    """
    图片列表
    """

    @classmethod
    def Create_empty(cls, item: str = "") -> "RecognizeResult":
        return cls(item=item, state=0, confident=0.0, result="", images=[])


class ContainerRecognizeResult(BaseModel):
    """
    VI001 反馈箱信息识别结果
    """

    has_container: bool
    """
    是否有箱
    """

    container_code: str
    """
    箱号
    """

    container_size: int
    """
    尺寸 20，40，45
    """

    recognize_details: dict[str, RecognizeResult]
    """
    识别详细结果
    """

    update_version: int
    """
    识别更新版本，从1开始，有结果变化加1，开锁后清零
    """

    @classmethod
    def Create_empty(cls) -> "ContainerRecognizeResult":
        recognize_details_cntr = {
            "container_code": RecognizeResult.Create_empty("container_code"),
            "container_door_direction": RecognizeResult.Create_empty("container_door_direction"),
            "container_damage": RecognizeResult.Create_empty("container_damage"),
            "container_lock": RecognizeResult.Create_empty("container_lock"),
            "container_type": RecognizeResult.Create_empty("container_type"),
            "container_iso": RecognizeResult.Create_empty("container_iso"),
        }
        return cls(
            has_container=False,
            container_code="",
            container_size=0,
            recognize_details=recognize_details_cntr,
            update_version=0,
        )


class ImageData(BaseModel):
    """
    图片数据
    """

    image: str
    """
    图片路径
    """

    datetime: int
    """
    时间戳，毫秒
    """


class TruckRecognizeResult(BaseModel):
    """
    VI002 反馈集卡识别结果
    """

    lane_id: str
    """
    车道号
    """

    tracking_id: str
    """
    物体追踪编号，用于区别与上一条识别的集卡是不是同一辆
    """

    has_truck: bool
    """
    有无集卡
    """

    truck_id: str
    """
    集卡号
    """

    truck_type: str
    """
    车辆类型，ITK内集卡，OTK外集卡，AIV无人车
    """

    truck_direction: str
    """
    left=左 right=右 none=未知  （电气房侧面向动力房侧）
    """

    recognize_details: Optional[dict[str, "RecognizeResult"]] = None
    """
    识别详细结果  (左右后续的那个识别项目)
    """

    truck_load_state: str
    """
    载箱状态000=无箱 100=前20尺 001=后20尺 010=中20尺 111=大箱40尺 121=大箱45尺  101=双箱
    """

    container_on_truck_front: "ContainerRecognizeResult"
    """
    靠车头的集装箱 20尺用 注意与载箱状态保持一致，无箱时为空
    """

    container_on_truck_center: "ContainerRecognizeResult"
    """
    中间的集装箱 40，45尺用 注意与载箱状态保持一致，无箱时为空
    """

    container_on_truck_rear: "ContainerRecognizeResult"
    """
    靠车尾的集装箱 20尺用 注意与载箱状态保持一致，无箱时为空
    """

    @classmethod
    def Create_empty(cls) -> "TruckRecognizeResult":
        recognize_details_truck = {
            "truck_id": RecognizeResult.Create_empty("truck_id"),
            "truck_type": RecognizeResult.Create_empty("truck_type"),
            "truck_direction": RecognizeResult.Create_empty("truck_direction"),
            "truck_load_state": RecognizeResult.Create_empty("truck_load_state"),
        }

        return cls(
            lane_id="00",
            tracking_id="",
            has_truck=False,
            truck_id="",
            truck_type="",
            truck_direction="",
            recognize_details=recognize_details_truck,  # 集卡详细识别结果
            truck_load_state="",
            container_on_truck_front=ContainerRecognizeResult.Create_empty(),
            container_on_truck_center=ContainerRecognizeResult.Create_empty(),
            container_on_truck_rear=ContainerRecognizeResult.Create_empty(),
        )


class RtgViException(BaseModel):
    """
    VI003 异常上报
    """

    exception_code: str
    """
    异常代码
    """

    detail: str
    """
    具体信息描述
    """

    happen_time: int
    """
    发生时间时间戳，单位毫秒
    """

    has_solved: bool
    """
    是否已解决
    """

    solve_time: int
    """
    解决时间时间戳，单位毫秒
    """


class SpreaderPositionStatus(BaseModel):
    """
    VI004 吊具姿态和位置上报
    """

    has_spreader: bool
    """
    True-目标下有吊具，False-目标下无吊具
    """

    spreader_x: float
    """
    吊具小车方向位置，单位：m
    """

    spreader_y: float
    """
    吊具小车方向位置，单位：m
    """

    spreader_z: float
    """
    吊具高度，单位：m
    """

    spreader_theta: float
    """
    吊具摆角，单位rad
    """

    spreader_zeta: float
    """
    吊具扭角，单位rad
    """

    spreader_roll: float
    """
    吊具左右倾，单位rad,左负右正
    """

    spreader_pitch: float
    """
    吊具前后倾，单位rad,前正后负
    """
    
    current_row_index: int
    """
    当前排位号, 车道=0，堆场从1开始
    """

    is_on_position: int	
    """
    (小车)是否到位 1=到位 0=未到位
    """
    container_height: float
    '''
    (吊具上)箱高，单位m
    '''


class GuideStatus(BaseModel):
    """
    VI007 反馈引导状态
    """

    lane_id: str
    """
    车道号
    """

    state: int
    """
    引导状态，0=未引导 1=引导中 2=引导到位 3=故障
    """

    truck_distance: float
    """
    集卡距离作业位置行驶距离
    """

    truck_move_direction: int
    """
    集卡需要移动的方向 1=到位 2=向左 3=向右 0=不在视野中
    """

    has_truck: int
    """
    0=无集卡 1=有集卡
    """

    is_on_position: bool
    """
    是否在集卡自動可作業範圍内 true=在範圍内 false=不在範圍内
    """

    @classmethod
    def Create_empty(cls, lane_id: str) -> "GuideStatus":
        return cls(
            lane_id=lane_id, state=0, truck_distance=0.0, truck_move_direction=0, has_truck=0, is_on_position=False
        )


class TruckContainerPosition(BaseModel):
    """
    VI008 反馈集卡和集装箱位置
    """

    lane_id: str
    """
    车道号
    """

    has_truck: bool
    """
    有无集卡
    """

    truck_x: float
    """
    目标集卡小车方向位置，单位：m
    """

    truck_y: float
    """
    目标集卡大车方向位置，单位：m
    """

    truck_z: float
    """
    目标集卡高度，单位：m
    """

    truck_t: float
    """
    目标集卡扭角，单位rad
    """

    container_count: int
    """
    集装箱数量
    """

    container1_x: float
    """
    （集装箱数量>0时填写）集装箱小车方向位置，单位：m
    """

    container1_y: float
    """
    （集装箱数量>0时填写）目标集装箱大车方向位置，单位：m
    """

    container1_z: float
    """
    （集装箱数量>0时填写）目标集装箱离地面高度，单位：m
    """

    container1_size: int
    """
    （集装箱数量>0时填写）集装箱尺寸
    """

    container1_t: float
    """
    （集装箱数量>0时填写）目标集装箱扭角，单位rad
    """

    container2_x: float
    """
    （集装箱数量>1时填写）集装箱小车方向位置，单位：m
    """

    container2_y: float
    """
    （集装箱数量>1时填写）目标集装箱大车方向位置，单位：m
    """

    container2_z: float
    """
    （集装箱数量>1时填写）目标集装箱离地面高度，单位：m
    """

    container2_size: int
    """
    （集装箱数量>1时填写）集装箱尺寸
    """

    container2_t: float
    """
    （集装箱数量>1时填写）目标集装箱扭角，单位rad
    """

    container_gap: float
    """
    （集装箱数量>1时填写）双箱间距，单位m
    """

    container_height_not_equal: bool
    """
    （集装箱数量>1时填写）双箱高度不一致
    """

    truck_direction: str
    """
    left=左 right=右 none=未知  （电气房侧面向动力房侧）
    """


class SafetyDetectionResult(BaseModel):
    """
    VI009 安全检测状态上报
    """

    area_code: int
    """
    区域编号 1=大车前左 2=大车前右 3=大车后左 4=大车后右 （电气房侧面向动力房侧）5=集卡车道 6=箱区
    """

    cam_code_list: list[str]
    """
    相机传感器列表
    """

    has_object: bool
    """
    是否有物体
    """

    has_person: bool
    """
    是否有人
    """

    object_distance: float
    """
    距离最近障碍物距离,单位米（用于大车轨道方向）
    """
    
    object_distance_camera:	float	
    """
    相机检测到的距离
    """
    
    object_distance_lidar: float	
    """雷达检测到的距离"""

    object_list: list["ObjectInfo"]
    """
    物体列表
    """

    state: int
    """
    区域检测状态  0=关闭 1=正常运行 2=故障
    """

    images: Optional[list["ImageData"]] = None

    @classmethod
    def Create_default(cls, area_code: int = 0) -> "SafetyDetectionResult":
        return cls(
            area_code=area_code,
            cam_code_list=[],
            has_object=False,
            has_person=False,
            object_distance=9999.0,
            object_distance_camera=9999.0,
            object_distance_lidar=9999.0,
            object_list=[],
            state=1,
            images=None,
        )


class ObjectInfo(BaseModel):
    """
    物体信息
    """

    object_type: str
    """
    物体类型 person，truck，rtg，container, other
    """

    position_x: float
    """
    物体横向位置坐标，单位米
    """

    position_y: float
    """
    物体横纵位置坐标，单位米
    """

    confidence: float
    """
    置信度，单位%
    """

    in_zone1: bool
    """
    在ZONE1区域内
    """

    in_zone2: bool
    """
    在ZONE2区域内
    """


class BayScanResult(BaseModel):
    """
    VI012 堆场扫描结果
    """

    bay_no: str
    """
    贝位号
    """

    gantry_pos: float
    """
    大车坐标
    """

    block: str
    """
    堆场号
    """

    top_object_height: float
    """
    当前贝位目标物位置高度，在非箱区区域时表示当前位置做高物体高度
    """

    adjacent_top_object_height: float
    """
    当前贝位大车方向相邻物体最高位置高度
    """

    bay_profile: list["SlotScanResult"]
    """
    在非箱区区域时为空
    """

    bay_size: int
    """
    贝位尺寸 20/40/45
    """


class SlotScanResult(BaseModel):
    """
    扫描结果
    """

    row_index: int
    """
    排位序号，从靠近车道的第一排为1
    """

    container_size: str
    """
    集装箱尺寸,"20f"-20尺集装箱,"40f"-40尺集装箱,"D20f"-双20,“empty”-空，"left20f"-偶数贝左侧有20尺，"right20f"-偶数贝右侧有20尺“45f”-45尺集装箱，"other"-其他
    """

    tier: int
    """
    层高
    """

    target_object_height: float
    """
    当前排位目标物位置高度
    """

    adjacent_left_object_height: float
    """
    当前排位大车左侧相邻物体最高位置高度
    """

    adjacent_right_object_height: float
    """
    当前排位大车右侧相邻物体最高位置高度
    """

    container_pos: list[float]
    """
    集装箱坐标
    """

    top_container_detect_state: int
    """
    最上层集装箱箱型识别状态  0=未识别 1=已识别
    """

    top_container_type: int
    """
    最上层集装箱箱型
    """

    state: int
    """
    扫描状态 0=未扫描 1=已扫描 2=扫描错误
    """

    conflict_state: int
    """
    相邻贝冲突状态 1=无冲突 2=有冲突
    """
    
    conflict_height: float
    """
    相邻贝冲突高度
    """


class GantryPositionData(BaseModel):
    """
    VI013 大车定位数据
    """

    block: str
    """
    所在堆场号
    """

    bay_no: str
    """
    当前贝位
    """

    bay_size: int
    """
    贝位尺寸
    """

    gantry_pos: float
    """
    大车位置
    """

    gps_position: list[float]
    """
    GPS定位坐标
    """

    gantry_deviation: int
    """
    大车偏差,单位毫米
    """

    gantry_angle: float
    """
    大车偏差角度，rad
    """

    gps_state: int
    """
    GPS状态 0=未连接 1=正常 2=故障
    """

    bay_on_position: bool
    """
    是否在贝位中心
    """

    in_auto_alignment_range: bool
    """
    是否在自动对位范围内
    """

    on_position_distance_1: int
    """动力房侧到贝位偏差 mm"""

    on_position_distance_2: int
    """
    动力房侧到贝位偏差
    """

    gantry_left_deviation: int
    """
    大车左侧相对车道中心位置偏差
    """

    gantry_right_deviation: int
    """
    大车右侧相对车道中心位置偏差
    """

    auto_steering_permit: bool
    """
    定位是否能够允许进行自动纠偏
    """

    vision_pos_state: int
    """
    视觉定位状态: 0=未检测, 1=可用, 2=不可用
    """

    vision_offset: float  # 距离贝位中心距离，左- / 右＋
    """
    刻度线线对位计算结果
    """

    vision_deviation1: float

    vision_deviation2: float


class SafetyConfig(BaseModel):
    """
    VI014 反馈当前安全设置
    """

    area_code: int
    """
    区域编号 1=大车前左 2=大车前右 3=大车后左 4=大车后右 （电气房侧面向动力房侧）5=集卡车道 6=箱区
    """

    zone_1_area: list[float]
    """
    远处区域多边形顶点坐标列表（以大车传感器为原点）
    """

    zone_2_area: list[float]
    """
    近处区域多边形顶点坐标列表（以大车传感器为原点）
    """


class SafetyAlarmStatus(BaseModel):
    """
    VI015 安全告警状态上报
    """

    anti_truck_lift: int
    """
    集卡防吊起 1=检测到吊起 0=无
    """

    anti_truck_cabin_smash: int
    """
    车头防砸 1=检测到安全风险 0=无
    """

    anti_truck_board_smash: int
    """
    车板防砸（压导板、超出车板放箱范围） 1=检测到安全风险 0=无
    """

    spreader_posture_exception: int
    """
    吊具姿态异常 1=有 0=无
    """

    spreader_container_posture_exception: int
    """
    吊具下集装箱姿态异常 1=有 0=无 (集装箱防异常吊起)
    """

    anti_truck_container_smash: int
    """
    车上集装箱防砸 1=检测到安全风险 0=无
    """

    stack_container_collision_bay_stop: int
    """
    吊具与箱区内相邻贝集装箱距离过近，需要停止
    0=无， 1=往左停止， 2=往右停止， 3=两侧停止
    """

    stack_container_collision_bay_limit: int
    """
    吊具与箱区内相邻贝集装箱距离过近，需要限速
    0=无， 1=往左限速， 2=往右限速， 3=两侧限速
    """

    stack_container_collision_row_stop: int
    """
    吊具与箱区内相邻排集装箱距离过近，需要停止
    0=无， 1=往前停止， 2=往后停止， 3=两侧停止
    """

    stack_container_collision_row_limit: int
    """
    吊具与箱区内相邻排集装箱距离过近，需要限速
    0=无， 1=往前限速， 2=往后限速， 3=两侧限速
    """

    seven_tier_alarm: int
    """
    7层警报 1=有 0=无
    """

    truck_lane_human_alarm: int
    """
    集卡道人员警报 1=有 0=无
    """

    stack_human_alarm: int
    """
    箱区人员警报 1=有 0=无
    """

    gantry_1_human_alarm: int
    """
    大车1号区域人员警报 1=有 0=无
    """

    gantry_2_human_alarm: int
    """
    大车2号区域人员警报 1=有 0=无
    """

    gantry_3_human_alarm: int
    """
    大车3号区域人员警报 1=有 0=无
    """

    gantry_4_human_alarm: int
    """
    大车4号区域人员警报 1=有 0=无
    """

    eRoom_outSide_human_alarm: int
    """
    电气房外侧人员警报 1=有 0=无
    """

    gantry_out_track: int
    """
    大车开出跑道 1=有 0=无
    """

    key_camera_disconnect: list[str]
    """
    关键相机连接中断列表
    """

    key_camera_quality_bad: list[str]
    """
    关键相机画质差列表
    """

    key_lidar_disconnect: list[str]
    """
    关键激光雷达连接中断列表
    """

    key_lidar_quality_bad: list[str]
    """
    关键激光雷达数据质量差列表
    """

    plc_data_lost: int
    """
    PLC数据接收失败 1=有 0=无
    """

    area_safety_detection_list: Optional[list[SafetyDetectionResult]]
    """
    各个区域安全检测安全检测结果， 1=大车前左/2=大车前右/3=大车后左/
    4=大车后右/5=集卡车道/6=堆场箱区/7=电气房外侧/8=电气房内侧
    """

    gantry_left_slow: bool = False
    """
        大车左减速 
    """
    gantry_right_slow: bool = False
    """
        大车右减速 
    """
    gantry_left_stop: bool = False
    """
        大车左停止 
    """
    gantry_right_stop: bool = False
    """
        大车右停止 
    """
    lidar_hoist_height_not_equal: int = 0
    """
    0=无有效结果，包括高于19m，有速度，以及配准失败
    1=配准有效且正常
    2=异常
    """
    landing_fault_detected: int = 0
    """
    着箱质量故障检测 1=开底 2=叠箱 0=OK
    """
    object_under_spreader_detected: int = 0
    """
    吊具下方有障碍物,禁止下降1=有 0=无←
    """
    object_under_spreader_detected_limit: int = 0
    """
    吊具下方有障碍物，减速. 0= 无 , 1=减速 ,2=轻微减速.
    """


class StackLandPosition(BaseModel):
    has_corner: bool
    corner_lu: list[int]
    corner_ld: list[int]
    corner_ru: list[int]
    corner_rd: list[int]
    has_line: bool
    line_lu: list[int]
    line_ld: list[int]
    line_ru: list[int]
    line_rd: list[int]
    laser_info: int
    vision_land_fault: int


class TruckLandPosition(BaseModel):
    row_index: int
    land_type: str
    land_x: float
    land_y: float
    land_z: float
    land_t: float


# endregion
