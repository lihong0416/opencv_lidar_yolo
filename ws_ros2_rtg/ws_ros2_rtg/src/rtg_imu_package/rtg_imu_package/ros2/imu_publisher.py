from py_common_package.utils import object_util
from rclpy.impl.rcutils_logger import RcutilsLogger
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.publisher import Publisher
from rclpy.timer import Timer
from rtg_common_package.base.imu_base import ImuBase, ImuData
from std_msgs.msg import Header
from sensor_device_interfaces.msg import ImuMsg
from builtin_interfaces.msg import Time


class ImuPublisher(Node):
    def __init__(self, device: ImuBase):
        super().__init__(f"rtg_imu_publisher_{device.id}")
        self.timer_period = 1 / device.config.frequency  # seconds
        self.device: ImuBase = device
        self.logger: RcutilsLogger = self.get_logger()
        self.publish_count = 0

        self.logger.info(f"IMU_{self.device.id}建立消息发布器")

        m_cb_group = MutuallyExclusiveCallbackGroup()

        self.publisher: Publisher = self.create_publisher(
            msg_type=ImuMsg,
            topic=self.device.topic,
            qos_profile=10,
            callback_group=m_cb_group,
        )

        self.timer: Timer = self.create_timer(
            timer_period_sec=self.timer_period,
            callback=self.timer_callback,
            callback_group=m_cb_group,
        )

    def timer_callback(self):
        imu_data: ImuData | None = self.device.read_data()
        if imu_data is None:
            self.logger.warn(f"IMU Id:{self.device.id} Data is None")
            return

        id = self.device.id
        msg: ImuMsg = ImuMsg()
        msg.imu_id = id
        object_util.shallow_copy(imu_data, msg)

        msg_header = Header()
        msg.source_timestamp = imu_data.timestamp
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"imu_frame_{id}"
        msg.header = msg_header

        self.publisher.publish(msg)
        # self.publish_count += 1
        # self.get_logger().info(
        #     message=f"IMU Id:{id} Publishing: {self.publish_count}"
        # )
        del imu_data
        del msg
        del msg_header
