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


class CameraPublisher(Node):
    def __init__(self, config: CameraConfig):
        self.config = config
        super().__init__(f"rtg_camera_publisher_{config.id}")
        self.logger: RcutilsLogger = self.get_logger()
        from ..devices.camera_factory import CameraFactory

        while (device := CameraFactory.Create(config)) is None:
            time.sleep(5)
            
        device.init_unitl_success()

        self.timer_period = 0.04  # seconds
        self.device: CameraBase = device
        self.cv_br: CvBridge = CvBridge()
        self.none_count = 0
        self.none_interval_count = 0

        self.logger.info(f"相机{self.device.id}建立消息发布器")

        m_cb_group = MutuallyExclusiveCallbackGroup()

        qos_profile_sensor_data.depth = 1
        self.publisher: Publisher = self.create_publisher(
            msg_type=CameraMsg,
            topic=self.device.topic,
            qos_profile=qos_profile_sensor_data,
            callback_group=m_cb_group,
        )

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
                if(self.device.id == 39):
                    self.logger.warn(f"Camera Id:{self.device.id} Frame None Count: {self.none_count} None Interval Count: {self.none_interval_count}")
                self.none_interval_count = 0
                return

            id = self.device.id
            msg = CameraMsg()
            msg.camera_id = id
            msg.frame = self.cv_br.cv2_to_imgmsg(frame_info.frame, "bgr8")


            msg_header = Header()
            msg_header.stamp = self.get_clock().now().to_msg()
            msg_header.frame_id = f"camera_frame_{id}"
            msg.header = msg_header
            msg.frame.header = msg_header

            self.publisher.publish(msg)
            self.none_interval_count += 1
        except Exception as e:
            print(f"Camera{self.config.id} publish unkown err: {e}")

    def destroy_node(self):
        self.device.quit()
        super().destroy_node()