import threading
import time
from rclpy.impl.rcutils_logger import RcutilsLogger
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.publisher import Publisher
from rclpy.timer import Timer
from rtg_common_package.base.camera_base import CameraBase, FrameStruct
from rtg_dao_package.entity import CameraConfig
from std_msgs.msg import Header
from cv_bridge import CvBridge
from sensor_device_interfaces.msg import CameraMsg
from rclpy.qos import qos_profile_sensor_data


class CameraReceiver(Node):
    def __init__(self, config: CameraConfig):
        self.config = config
        super().__init__(f"rtg_camera_receiver_{config.id}")
        self.logger: RcutilsLogger = self.get_logger()
        from ..devices.camera_factory import CameraFactory

        while (device := CameraFactory.Create(config)) is None:
            time.sleep(5)
            
        device.init_unitl_success()

        self.timer_period = 0.04  # seconds
        self.device: CameraBase = device
        self.frame_info: FrameStruct | None = None
        
        self.logger.info(f"相机{self.device.id}建立消息接收器")

        m_cb_group = MutuallyExclusiveCallbackGroup()
        self.timer: Timer = self.create_timer(
            timer_period_sec=self.timer_period,
            callback=self.timer_callback,
            callback_group=m_cb_group,
        )

    def timer_callback(self):
        try:
            frame_info: FrameStruct | None = self.device.get_frame()
            if frame_info is None:
                self.none_count += 1
                self.none_interval_count = 0
                return
            self.frame_info = frame_info

        except Exception as e:
            print(f"Camera{self.config.id} get frame unkown err: {e}")

    def destroy_node(self):
        self.device.quit()
        super().destroy_node()