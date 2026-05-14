from enum import Enum


class ExceptionCodeEnum(Enum):
    '''
        与主控通讯的异常代码，EXXX四位字符，如E123。
        第一位固定E代表异常，第二位是模块编号，1=控制，2=感知，后两位编号顺序自定义
    '''

    E000 = "E000"
    """ 未知异常， 
        details （捕获异常）"""

    E101 = "E101"
    """ 控制模块无法获取最新plc数据 plctopic（相差500ms）, 
        details （当前时间|上一条plc消息时间） """

    E102 = "E102"
    """ 大车动作时无法获取最新大车定位数据GantryPosMsg（相差500ms）, 
        details （当前时间|上一条plc消息时间） """

    E103 = "E103"
    """ 小车动作时无法获取最新吊具定位数据SpreaderPosMsg（相差500ms）, 
        details （当前时间|上一条plc消息时间） """

    E104 = "E104"
    """ 堆场抓放动作时无法获取最新抓放定位数据StackLandPos/TruckLandPos（相差500ms）, 
        details （当前时间|上一条plc消息时间） """

    E105 = "E105"
    """ 大车位置超出自动作业范围（与设置的大车作业范围比较 / (任务开始-1m，目标位置+1m) ），
        details （当前大车位置 | 作业范围[大车起始位置, 大车终止位置]） """

    E106 = "E106"
    """ 大车偏差超出自动作业范围（1、自定义的自动作业范围，TODO 暂取-125-125mm ），
        details（当前大车偏差 | 作业范围[大车偏差下界, 大车偏差上界限]）  """

    E107 = "E107"
    """ 小车超出自动作业范围（1、自定义的自动作业范围，TODO 暂取-0.1-18m / 2、(任务开始-1m，目标位置+1m)），
        details（当前小车位置 | 作业范围[小车起始位置, 小车终止位置]）  """

    E108 = "E108"
    """ 起升出自动作业范围（1、自定义的自动作业范围，TODO 暂取2-21m / 2、(任务开始-1m，目标位置+1m)），
        details（当前起升位置 | 作业范围[起升起始位置, 起升终止位置]）"""

    E109 = "E109"
    """ 吊具摆动超出自动作业范围 （自定义的自动作业范围，TODO 暂取-0.4 - 0.4m），  
        details（当前吊具小车方向偏差 | 吊具大车方向偏差 | 作业范围[起升起始位置, 起升终止位置]） """

    E110 = "E110"
    """ 吊具角度超出自动作业范围（自定义的自动作业范围，TODO 暂取-3 - 3°） 
        details（当前吊具左右旋角度 | 当前吊具前后倾角度 | 当前吊具左右倾角度 | 作业范围[起升起始位置, 起升终止位置]）"""

    E111 = "E111"
    """ 相邻轮胎吊大车位置距离＜16m（待定），
        details (当前大车位置 | 左侧大车位置 | 右侧大车位置) """

    E113 = "E113"
    """ 大车速度反馈异常，给定大车速度与反馈相差0.2m/s且持续0.5s
        details （给定大车速度 | 实际大车速度） """

    E114 = "E114"
    """ 小车速度反馈异常，给定大车速度与反馈相差0.2m/s且持续0.5s
        details （给定小车速度 | 实际小车速度） """

    E115 = "E115"
    """ 起升速度反馈异常，给定大车速度与反馈相差0.2m/s且持续0.5s
        details （给定起升速度 | 实际起升速度） """

    E116 = "E116"
    """ VI015 安全相关判断  
        details （key_name|key_name.item）"""

    E117 = "E117"
    """ 自动动作超时，包括大车、小车、起升、吊具调整、抓放控制、开闭锁动作
        details（move_step|cost_time）"""

    E118 = "E118"
    """  任务执行失败内部中断，TODO  
        details （taskid | movestep | exception）"""

    E119 = "E119"
    """ 控制模块节点进程中断 / ct 节点退出时 TODO
        details （ exception ）"""

    E120 = "E120"
    """  
        自动动大车，无向左permit 
        details （ exception ）
    """

    E121 = "E121"
    """  
        自动动大车，无向右permit
        details （ exception ）
    """

    E122 = "E122"
    """
        自动动起升，无向上permit
    """

    E123 = "E123"
    """
        自动动起升，无向下permit
    """

    E124 = "E124"
    """
        自动动小车，无向前permit
    """

    E125 = "E125"
    """
        自动动小车，无向后permit
    """

    E126 = "E126"
    """
        自动抓箱定位数据异常
    """

    E127 = "E127"
    """
        堆场自动叠箱定位数据异常
    """

    E128 = "E128"
    """
        堆场自动开底定位数据异常
    """

    E129 = "E129"
    """
        作业目标排与相邻排间距小，无法自动作业
    """

    E130 = "E130"
    """
        车道侧放箱定位数据异常
    """

    E131 = "E131"
    """
        自动叠箱次数超出
    """    

    E201 = "E201"
    """ 子功能节点连续5帧取不到相机数据 device_list [all] 
        details （node_name | cam_name | cam_ip）"""

    E202 = "E202"
    """ 
        子功能节点连续5帧取不到雷达数据
        details （node_name |device name | device ip ） 
        TODO 激光雷达状态异常（获取state反馈不在normal）     
    """

    E203 = "E203"
    """ 子功能节点连续5帧取不到plc数据 device_list [all] 
        details （node_name | device name | device ip）"""

    E204 = "E204"
    """ 大车定位节点连续5帧取不到RTK数据 device_list [all] 
        details （node_name | plc_name | cam_ip）"""

    E205 = "E205"
    """ 吊具定位节点连续5帧取不到imu数据 device_list [all] 
        details （node_name | device name | device ip）"""

    E206 = "E206"
    """ 初始化时分配显卡失败（显卡数量小于2） TODO
        details （algl name | gpu id ）"""

    E207 = "E207"
    """ 算法节点进程中断 节点心跳判断 / 程序退出时 TODO
        details （algl name | exception ）"""

    E208 = "E208"
    """ 感知模块节点进程中断 / VI节点程序退出时 TODO
        details （ exception ）"""

    E209 = "E209"
    """ 相机图像质量异常（连续多帧图像质量差）
        details （camera_id | quality_issue_type | consecutive_bad_frames）"""
    
    E210 = "E210"
    """ 
        子功能节点雷达被遮挡
        details （node_name |device name | device ip ） 
    """
