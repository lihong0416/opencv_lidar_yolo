import time
import threading
import signal
import sys
import os
import cv2
import numpy as np
from typing import Optional, Dict, Callable
from rclpy.publisher import Publisher
from rclpy.node import Node
from rclpy.timer import Timer
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from std_msgs.msg import Header
from rtg_algorithm_interfaces.msg import RtgExceptionMsg, NodeHeartbeatMsg
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
from rclpy.qos import qos_profile_sensor_data

class ExceptionReporter:
    """
    通用异常上报和心跳检测工具类
    用于RTG系统中各节点的异常上报和设备状态监控
    
    包含两种心跳机制：
    1. 节点心跳：向VI发布节点状态，确认节点本身OK
    2. 设备心跳检测：检测各设备数据是否正常，用于异常上报
    """
    
    def __init__(self, node: Node, exception_publisher: Publisher,
                 heartbeat_check_interval: float = 60.0, heartbeat_timeout_threshold: float = 120.0,
                 enable_node_exit_reporting: bool = True):
        """
        初始化异常上报器
        
        Args:
            node: ROS2节点实例
            exception_publisher: 异常消息发布器
            heartbeat_check_interval: 设备心跳检测间隔（秒），默认60秒
            heartbeat_timeout_threshold: 设备心跳超时阈值（秒），默认120秒
            enable_node_exit_reporting: 是否启用节点退出自动上报，默认True
        """
        self.node = node
        self.exception_publisher = exception_publisher
        self.heartbeat_check_interval = heartbeat_check_interval
        self.heartbeat_timeout_threshold = heartbeat_timeout_threshold
        self.enable_node_exit_reporting = enable_node_exit_reporting
        
        # 设备心跳检测相关（用于检测各设备数据是否正常）
        self.device_status: Dict[str, Dict] = {}  # 存储各设备状态
        self.health_check_callbacks: Dict[str, Callable] = {}  # 存储各设备的健康检查回调
        self.device_heartbeat_check_timer = None  # 设备心跳检测定时器
        self._lock = threading.Lock()  # 线程锁
        
        # 连续空帧检测相关
        self.empty_frame_threshold: int = 10  # 连续空帧阈值，默认10帧
        
        # 图像质量检测相关
        self.image_quality_classifier = None  # 图像质量分类器
        self.quality_bad_frame_counters: Dict[str, int] = {}  # 记录每个相机的质量差帧计数
        self.quality_bad_frame_threshold: int = 10  # 连续质量差帧阈值，默认10帧
        # 图像质量检查默认启用（仅对相机设备）
        
        # 初始化图像质量分类器 - 已注释用于显存测试
        # self._init_image_quality_classifier()
        
        # 节点退出上报相关
        self._exit_reported = False  # 是否已经上报过退出异常
        self._original_signal_handlers = {}  # 保存原始信号处理器
        
        # 节点心跳发布器相关（用于向VI发布节点状态）
        self.node_heartbeat_publisher = None  # 节点心跳发布器
        self.node_heartbeat_timer = None  # 节点心跳发送定时器
        self.node_heartbeat_interval = 2.0  # 节点心跳发送间隔（秒）
        
        # 初始化设备心跳检测定时器
        self._init_device_heartbeat_timer()
        
        # 注册节点退出信号处理器
        if self.enable_node_exit_reporting:
            self._register_exit_signal_handlers()
        
    def report_exception(self, exception_code: ExceptionCodeEnum, detail: str = "") -> bool:
        """
        上报异常到主控
        
        Args:
            exception_code: 异常代码枚举
            detail: 异常详细信息，如果为空则使用枚举中定义的详细信息
            
        Returns:
            bool: 是否成功上报
        """
        try:
            exception_code_str = exception_code.value
            
            # 构建详细信息，在开头添加节点名
            node_name = self.node.get_name()
            if detail:
                full_detail = f"({node_name}) {detail}"
            else:
                # 使用枚举中定义的详细信息
                full_detail = f"({node_name}) {exception_code_str}"
            
            # 创建异常消息
            exception_msg = RtgExceptionMsg()
            exception_msg.exception_code = exception_code_str
            exception_msg.detail = full_detail
            exception_msg.happen_time = int(time.time() * 1000)  # 毫秒时间戳
            exception_msg.has_solved = False
            exception_msg.solve_time = 0
            
            # 添加消息头
            msg_header = Header()
            msg_header.stamp = self.node.get_clock().now().to_msg()
            msg_header.frame_id = f"{node_name}_frame"
            exception_msg.header = msg_header
            
            # 发布异常消息
            self.exception_publisher.publish(exception_msg)
            
            # 记录日志
            self.node.get_logger().warning(f"异常上报: {exception_code_str} - {full_detail}")
            
            return True
            
        except Exception as e:
            self.node.get_logger().error(f"异常上报失败: {e}")
            return False
    
    def _init_device_heartbeat_timer(self):
        """初始化设备心跳检测定时器（用于检测各设备数据是否正常）"""
        cb_group = MutuallyExclusiveCallbackGroup()
        
        self.device_heartbeat_check_timer = self.node.create_timer(
            timer_period_sec=self.heartbeat_check_interval,
            callback=self._device_heartbeat_check_callback,
            callback_group=cb_group
        )
    
    def enable_node_heartbeat_publisher(self, interval: float = 2.0):
        """
        启用节点心跳发布器（用于向VI发布节点状态）
        
        Args:
            interval: 节点心跳发送间隔（秒），默认2秒
        """
        try:
            self.node_heartbeat_interval = interval
            
            # 创建节点心跳发布器
            self.node_heartbeat_publisher = self.node.create_publisher(
                msg_type=NodeHeartbeatMsg,
                topic="/algl/NodeHeartbeat",
                qos_profile=qos_profile_sensor_data
            )
            
            # 创建节点心跳发送定时器
            cb_group = MutuallyExclusiveCallbackGroup()
            self.node_heartbeat_timer = self.node.create_timer(
                timer_period_sec=interval,
                callback=self._send_node_heartbeat,
                callback_group=cb_group
            )
            
            self.node.get_logger().info(f"节点心跳发布器已启用，间隔: {interval}s")
            
        except Exception as e:
            self.node.get_logger().error(f"启用节点心跳发布器失败: {e}")
    
    def _send_node_heartbeat(self):
        """发送节点心跳消息（向VI发布节点状态）"""
        try:
            if self.node_heartbeat_publisher is None:
                return
                
            # 创建节点心跳消息
            heartbeat_msg = NodeHeartbeatMsg()
            heartbeat_msg.header = Header()
            heartbeat_msg.header.stamp = self.node.get_clock().now().to_msg()
            heartbeat_msg.node_name = self.node.get_name()
            
            # 发布节点心跳消息
            self.node_heartbeat_publisher.publish(heartbeat_msg)
            
        except Exception as e:
            self.node.get_logger().error(f"发送节点心跳消息失败: {e}")
    
    def register_device(self, device_id: str, health_check_callback: Optional[Callable[[], bool]] = None,
                       exception_code: Optional[ExceptionCodeEnum] = None, device_name: str = "",
                       heartbeat_timeout: Optional[float] = None):
        """
        注册设备到设备心跳检测系统（用于检测各设备数据是否正常）
        
        支持的设备类型：
        - camera_xxx: 相机设备（多个，FrameStruct数据，需要数据质量检查）
        - plc: PLC设备（只有一个，PlcMsg数据，只需要超时检查）
        - lidar_xxx: 雷达设备（多个，预留接口，只需要超时检查）
        
        Args:
            device_id: 设备唯一标识（格式：camera_xxx, plc, lidar_xxx）
            health_check_callback: 健康检查回调函数，返回True表示正常，False表示异常（可选）
            exception_code: 设备异常时使用的异常代码（可选）
            device_name: 设备名称，用于日志显示
            heartbeat_timeout: 设备特定的心跳超时时间（秒），如果为None则使用全局超时时间
        """
        with self._lock:
            if device_id in self.device_status:
                self.node.get_logger().warning(f"设备 {device_id} 已存在，将被覆盖")
            
            # 使用设备特定的超时时间，如果没有指定则使用全局超时时间
            device_timeout = heartbeat_timeout if heartbeat_timeout is not None else self.heartbeat_timeout_threshold
            
            self.device_status[device_id] = {
                'device_name': device_name or device_id,
                'last_heartbeat': time.time(),
                'last_check_time': time.time(),
                'status': 'unknown',  # unknown, healthy, unhealthy
                'exception_code': exception_code,
                'consecutive_failures': 0,
                'total_checks': 0,
                'last_callback_time': time.time(),  # 所有设备都启用自动心跳检测
                'heartbeat_timeout': device_timeout  # 设备特定的超时时间
            }
            
            if health_check_callback:
                self.health_check_callbacks[device_id] = health_check_callback
            
            self.node.get_logger().info(f"设备 {device_id} ({device_name or device_id}) 已注册到心跳检测系统")
    
    def unregister_device(self, device_id: str):
        """
        从心跳检测系统注销设备
        
        Args:
            device_id: 设备唯一标识
        """
        with self._lock:
            if device_id in self.device_status:
                del self.device_status[device_id]
                if device_id in self.health_check_callbacks:
                    del self.health_check_callbacks[device_id]
                self.node.get_logger().info(f"设备 {device_id} 已从心跳检测系统注销")
            else:
                self.node.get_logger().warning(f"设备 {device_id} 不存在于心跳检测系统中")
    
    
    def update_callback_heartbeat(self, device_id: str, callback_data=None):
        """
        更新设备心跳时间戳（用于设备心跳检测系统）
        
        Args:
            device_id: 设备唯一标识
            callback_data: callback接收到的数据
            
        Returns:
            bool: True表示数据有效，False表示数据无效（空帧或异常）
        """
        if device_id in self.device_status:
            current_time = time.time()
            device_info = self.device_status[device_id]
            
            # 先进行数据质量检查
            data_valid = self._check_data_quality(device_id, callback_data, device_info)
            
            if data_valid:
                # 记录之前的状态，用于检查状态变化
                previous_status = device_info['status']
                
                device_info['last_heartbeat'] = current_time
                device_info['status'] = 'healthy'
                device_info['consecutive_failures'] = 0
                
                # 检查是否需要上报异常解决状态（从unhealthy恢复到healthy）
                if previous_status == 'unhealthy' and device_info['status'] == 'healthy':
                    current_time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                    self.report_exception_solved(device_info['exception_code'], f"{device_info['device_name']}设备恢复正常，恢复时间: {current_time_str}")
                # 对于相机设备，即使数据有效也要进行图像质量检测
                if device_id.startswith('camera_'):
                    self._check_image_quality(device_id, callback_data, device_info)
            else:
                # 数据无效时，不更新心跳时间戳，但记录连续失败
                device_info['consecutive_failures'] += 1
                
                # 连续空帧检测（所有设备达到阈值时上报异常）
                if (device_info['consecutive_failures'] >= self.empty_frame_threshold and
                    device_info['status'] != 'unhealthy'):
                    
                    device_info['status'] = 'unhealthy'
                    device_name = device_info.get('device_name', device_id)
                    self.node.get_logger().warning(f"Device {device_id} received {device_info['consecutive_failures']} consecutive invalid frames")
                    
                    if device_info.get('exception_code'):
                        detail = f"Device {device_id} received {device_info['consecutive_failures']} consecutive empty frames, device may be abnormal"
                        self.report_exception(device_info['exception_code'], detail)
                        self.node.get_logger().warning(f"已上报连续空帧异常: {device_id}")
                    else:
                        self.node.get_logger().warning(f"设备 {device_id} 没有配置异常代码，无法上报连续空帧异常")
                
            return data_valid
        else:
            self.node.get_logger().warning(f"设备 {device_id} 未注册到心跳检测系统")
            return False
    
    
    def _check_data_quality(self, device_id: str, callback_data, device_info: dict) -> bool:
        """
        检查数据质量，判断数据是否有效
        
        Args:
            device_id: 设备唯一标识
            callback_data: callback接收到的数据
            device_info: 设备信息字典
            
        Returns:
            bool: True表示数据有效，False表示数据无效
        """
        try:
            if device_id.startswith('camera_'):
                # 相机数据质量检查
                if callback_data is None:
                    self.node.get_logger().debug(f"数据质量检查 {device_id}: callback_data is None")
                    return False
                elif not hasattr(callback_data, 'frame') or callback_data.frame is None:
                    self.node.get_logger().debug(f"数据质量检查 {device_id}: frame is None")
                    return False
                elif hasattr(callback_data.frame, 'size') and callback_data.frame.size == 0:
                    self.node.get_logger().debug(f"数据质量检查 {device_id}: frame.size == 0")
                    return False
                else:
                    return True
            elif device_id == 'plc':
                if callback_data is None:
                    self.node.get_logger().debug(f"数据质量检查 {device_id}: callback_data is None")
                    return False
                else:
                    return True
            else:
                return True
                
        except Exception as e:
            self.node.get_logger().error(f"数据质量检查失败 {device_id}: {e}")
            return False

    def _check_image_quality(self, device_id: str, frame_data, device_info: Optional[dict] = None) -> bool:
        """
        检查图像质量并上报异常（合并了数据质量检查和异常上报功能）
        
        Args:
            device_id: 设备唯一标识
            frame_data: FrameStruct数据
            device_info: 设备信息字典（可选，用于异常上报）
            
        Returns:
            bool: True表示数据质量正常，False表示异常
        """
        try:
            # 基本数据结构检查
            if not hasattr(frame_data, 'frame') or frame_data.frame is None:
                return False
            
            # 获取图像数据
            img = frame_data.frame
            
            # 图像尺寸检查
            if img.size == 0:
                return False
            
            height, width = img.shape[:2]
            if height < 100 or width < 100:  # 图像太小
                return False
            
            # 图像质量检测（使用分类模型） - 已注释用于显存测试
            # 直接返回True，跳过分类器检测
            quality_ok = True
            
            # 注释掉分类器相关代码
            # if self.image_quality_classifier is None:
            #     self.node.get_logger().error(f"图像质量分类器未初始化，无法检测 {device_id}")
            #     return False
            # 
            # # 使用分类模型检测图像质量
            # quality_result = self.image_quality_classifier.infer([img])
            # if not quality_result or len(quality_result) == 0 or len(quality_result[0]) == 0:
            #     self.node.get_logger().error(f"图像质量检测 {device_id}: 模型推理结果为空")
            #     return False
            # 
            # class_id, class_name, confidence = quality_result[0][0]
            # 
            # # 假设类别1表示正常，类别0表示异常
            # if class_id == 0:  # 异常图像且置信度高
            #     self.node.get_logger().debug(f"图像质量检测 {device_id}: 检测到异常图像，置信度: {confidence:.3f}")
            #     quality_ok = False
            # elif class_id == 1:  # 正常图像
            #     quality_ok = True

            # 如果提供了device_info，进行异常上报逻辑
            if device_info is not None:
                if not quality_ok:
                    # 图像质量差，增加计数
                    if device_id not in self.quality_bad_frame_counters:
                        self.quality_bad_frame_counters[device_id] = 0
                    self.quality_bad_frame_counters[device_id] += 1
                    # 连续多张质量差帧时上报异常
                    if (self.quality_bad_frame_counters[device_id] >= self.quality_bad_frame_threshold and
                        device_info['status'] != 'unhealthy'):
                        device_name = device_info.get('device_name', device_id)
                        self.node.get_logger().warning(f"Camera {device_id} received {self.quality_bad_frame_counters[device_id]} consecutive bad quality frames")
                        
                        detail = f"Camera {device_id} received {self.quality_bad_frame_counters[device_id]} consecutive bad quality frames, image quality may be abnormal"
                        self.report_exception(device_info['exception_code'], detail)
                        self.node.get_logger().warning(f"已上报图像质量异常: {device_id}")
                        # 设置设备状态为unhealthy，以便后续正常数据到达时能触发异常解决上报
                        device_info['status'] = 'unhealthy'

                else:
                    # 图像质量正常，重置计数
                    if device_id in self.quality_bad_frame_counters:
                        if self.quality_bad_frame_counters[device_id] >= self.quality_bad_frame_threshold:
                            # 如果之前有质量异常，现在恢复正常，上报异常解决
                            device_name = device_info.get('device_name', device_id)
                            self.node.get_logger().info(f"Camera {device_id} 图像质量恢复正常")
                            if device_info.get('exception_code'):
                                detail = f"Camera {device_id} 图像质量异常已解决，设备恢复正常"
                                self.report_exception_solved(device_info['exception_code'], detail)
                        self.quality_bad_frame_counters[device_id] = 0
            
            return quality_ok
            
        except Exception as e:
            self.node.get_logger().error(f"检查相机 {device_id} 图像质量失败: {e}")
            return False

    def _init_image_quality_classifier(self):
        """初始化图像质量分类器"""
        try:
            # 添加utils模块路径到sys.path，解决模型文件中的导入问题
            import sys
            import os
            utils_path = os.path.join(os.path.dirname(__file__), '..', '..', 'algorithms_package', 'algorithms_package', 'algorithms', 'yolov5', 'yolo_utils')
            if utils_path not in sys.path:
                sys.path.insert(0, utils_path)
            
            # 导入分类器和配置
            from algorithms_package.algorithms.yolov5.predictor.cls_predictor import YOLOv5Classifier
            from algorithms_package.configs import config_cls_image_quality
            
            # 创建分类器（使用与其他检测器相同的方式）
            self.image_quality_classifier = YOLOv5Classifier.from_config(config_cls_image_quality)
            
            self.node.get_logger().info("图像质量分类器初始化成功")
            
        except Exception as e:
            import traceback
            error_msg = f"初始化图像质量分类器失败: {e}"
            self.node.get_logger().error(error_msg)
            self.node.get_logger().error(f"详细错误信息:\n{traceback.format_exc()}")
            # 不抛出异常，允许系统继续运行
            self.image_quality_classifier = None
    
    
    def _device_heartbeat_check_callback(self):
        """设备心跳检测定时器回调（检测各设备数据是否正常）"""
        try:
            current_time = time.time()
            
            # 无锁版本：直接遍历设备状态
            for device_id, device_info in self.device_status.items():
                last_heartbeat = device_info.get('last_heartbeat')
                
                if last_heartbeat is None:
                    continue  # 从未收到过有效数据，跳过
                
                # 检查设备心跳超时（基于last_heartbeat，即最后有效数据的时间）
                device_timeout = device_info.get('heartbeat_timeout', self.heartbeat_timeout_threshold)
                heartbeat_age = current_time - last_heartbeat
                
                if heartbeat_age > device_timeout:
                    # 设备心跳超时，上报异常（避免重复上报）
                    if (device_info['exception_code'] and 
                        device_info['status'] != 'unhealthy'):
                        
                        device_name = device_info['device_name']
                        last_heartbeat_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(last_heartbeat))
                        current_time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                        detail = f"Device {device_name} heartbeat timeout, no valid data received for {heartbeat_age:.3f}s (timeout threshold: {device_timeout}s), last received: {last_heartbeat_time}, current time: {current_time_str}"
                        self.report_exception(device_info['exception_code'], detail)
                        self.node.get_logger().warning(f"已上报设备心跳超时异常: {device_name}")
                        # 设置设备状态为unhealthy，以便后续正常数据到达时能触发异常解决上报
                        device_info['status'] = 'unhealthy'
                
        except Exception as e:
            self.node.get_logger().error(f"设备心跳检测回调执行失败: {e}")
    
    
    
    def _register_exit_signal_handlers(self):
        """注册节点退出信号处理器"""
        try:
            # 保存原始信号处理器
            self._original_signal_handlers[signal.SIGINT] = signal.signal(signal.SIGINT, self._signal_handler)
            self._original_signal_handlers[signal.SIGTERM] = signal.signal(signal.SIGTERM, self._signal_handler)
            
            self.node.get_logger().info("节点退出信号处理器已注册")
        except Exception as e:
            self.node.get_logger().error(f"注册节点退出信号处理器失败: {e}")
    
    def _signal_handler(self, signum, frame):
        """信号处理器，用于节点退出时上报异常"""
        try:
            if not self._exit_reported:
                self._exit_reported = True
                
                # 上报节点退出异常
                current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                node_name = self.node.get_name()
                detail = f"节点收到信号{signum}退出: {current_time}|节点名称: {node_name}"
                
                self.report_exception(ExceptionCodeEnum.E207, detail)
                
                # 确保消息发送
                time.sleep(0.1)
                
                self.node.get_logger().info(f"节点退出异常已上报: {node_name}")
            
            # 调用原始信号处理器
            if signum in self._original_signal_handlers:
                original_handler = self._original_signal_handlers[signum]
                if original_handler and original_handler != signal.SIG_DFL:
                    original_handler(signum, frame)
                else:
                    # 如果没有原始处理器，使用默认行为
                    sys.exit(0)
            else:
                sys.exit(0)
                
        except Exception as e:
            self.node.get_logger().error(f"信号处理器执行失败: {e}")
            sys.exit(1)

    def destroy(self):
        """销毁异常上报器，清理资源"""
        try:
            # 在销毁前上报节点退出异常（如果还没有上报过）
            if self.enable_node_exit_reporting and not self._exit_reported:
                self._exit_reported = True
                current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                node_name = self.node.get_name()
                detail = f"节点正常销毁退出: {current_time}|节点名称: {node_name}"
                self.report_exception(ExceptionCodeEnum.E207, detail)
                time.sleep(0.1)  # 确保消息发送
            
            # 恢复原始信号处理器
            for signum, original_handler in self._original_signal_handlers.items():
                try:
                    signal.signal(signum, original_handler)
                except:
                    pass
            
            # 清理定时器
            if self.device_heartbeat_check_timer:
                self.device_heartbeat_check_timer.cancel()
            if self.node_heartbeat_timer:
                self.node_heartbeat_timer.cancel()
            
            # 清理数据
            with self._lock:
                self.device_status.clear()
                self.health_check_callbacks.clear()
                self.quality_bad_frame_counters.clear()
            
            self.node.get_logger().info("异常上报器已销毁")
            
        except Exception as e:
            self.node.get_logger().error(f"销毁异常上报器时发生异常: {e}")
    
    def report_exception_solved(self, exception_code: ExceptionCodeEnum, 
                               detail: str = "") -> bool:
        """
        上报异常已解决
        
        Args:
            exception_code: 异常代码枚举
            detail: 解决详情
            
        Returns:
            bool: 是否成功上报
        """
        try:
            exception_code_str = exception_code.value
            
            # 构建详细信息
            node_name = self.node.get_name()
            if detail:
                full_detail = f"({node_name}) {detail}"
            else:
                full_detail = f"({node_name}) Exception resolved"
            
            # 创建异常解决消息
            exception_msg = RtgExceptionMsg()
            exception_msg.exception_code = exception_code_str
            exception_msg.detail = full_detail
            exception_msg.happen_time = int(time.time() * 1000)  # 毫秒时间戳
            exception_msg.has_solved = True
            exception_msg.solve_time = int(time.time() * 1000)  # 毫秒时间戳
            
            # 添加消息头
            msg_header = Header()
            msg_header.stamp = self.node.get_clock().now().to_msg()
            msg_header.frame_id = f"{node_name}_frame"
            exception_msg.header = msg_header
            
            # 发布异常解决消息
            self.exception_publisher.publish(exception_msg)

            self.node.get_logger().info(f"异常解决上报: {exception_code_str} - {full_detail}")
            
            return True
            
        except Exception as e:
            self.node.get_logger().error(f"异常解决上报失败: {e}")
            return False
    
    # 重复上报相关方法已移除，现在每次调用都会直接上报异常


def create_exception_reporter(node: Node, topic: str = "/algl/RtgExceptionMsg", 
                            qos_profile=None, heartbeat_check_interval: float = 60.0,
                            heartbeat_timeout_threshold: float = 120.0,
                            enable_node_exit_reporting: bool = True) -> ExceptionReporter:
    """
    创建异常上报器的便捷函数
    
    Args:
        node: ROS2节点实例
        topic: 异常上报话题
        qos_profile: QoS配置
        heartbeat_check_interval: 设备心跳检测间隔（秒），默认60秒
        heartbeat_timeout_threshold: 设备心跳超时阈值（秒），默认120秒
        enable_node_exit_reporting: 是否启用节点退出自动上报，默认True
        
    Returns:
        ExceptionReporter: 异常上报器实例
    """
    # if qos_profile is None:
    #     qos_profile = qos_profile_sensor_data
    
    # 创建异常发布器
    exception_publisher = node.create_publisher(
        msg_type=RtgExceptionMsg,
        topic=topic,
        qos_profile=qos_profile or 10
    )
    
    # 创建并返回异常上报器
    return ExceptionReporter(node, exception_publisher, heartbeat_check_interval, 
                           heartbeat_timeout_threshold, enable_node_exit_reporting)
