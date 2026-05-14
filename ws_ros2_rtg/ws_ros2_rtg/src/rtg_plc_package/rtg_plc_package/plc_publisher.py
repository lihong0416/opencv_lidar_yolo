import time

from rclpy.impl.rcutils_logger import RcutilsLogger
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.publisher import Publisher
from rclpy.timer import Timer
from rtg_common_package import plc_utils
from rtg_common_package.base.zmq_api_base import ZmqApiNodeBase
from rtg_common_package.data_objects.api_msg import ApiMsg, PlcRtgStatus
from rtg_common_package.data_objects.enums.api_enum import ApiMsgNameEnum
from rtg_common_package.service.api_msg_service import ZmqTask
from rtg_dao_package.entity import ApiConfig, PlcConfig
from rtg_dao_package.entity_manager import PlcDao
from std_msgs.msg import Header
from sensor_device_interfaces.msg import PlcMsg
from rclpy.qos import qos_profile_sensor_data
from rclpy.qos import QoSProfile

class PlcApiSubscriber(ZmqApiNodeBase):
    def __init__(self):
        self.plc_dao: PlcDao = PlcDao()
        plc_config: PlcConfig = self.plc_dao.get_by_id(35)
        node = PlcPublisher(plc_config)
        self.node: PlcPublisher = node
        api_config = ApiConfig()
        api_config.zmq_boardcast_pub_url = plc_config.url
        super().__init__(api_config, node)

    @ZmqTask(ApiMsgNameEnum.MC001)
    def recv_mc001(self, msg: ApiMsg[PlcRtgStatus]):
        # if msg.data:
        #     self.node.plc_msg = msg
        self.node.timer_callback(msg)

class PlcPublisher(Node):
    def __init__(self, config: PlcConfig):
        super().__init__(f"rtg_plc_node_{config.id}")
        self.config = config
        self.timer_period = 1 / config.frequency # seconds
        self.logger: RcutilsLogger = self.get_logger()
        self.publish_count = 0
        self.plc_qos_profile = QoSProfile(depth=1)

        self.logger.info(f"PLC建立消息发布器")

        m_cb_group = MutuallyExclusiveCallbackGroup()

        qos_profile_sensor_data.depth = 1
        self.publisher: Publisher = self.create_publisher(
            msg_type=PlcMsg,
            topic=config.get_topic_str(),
            qos_profile=qos_profile_sensor_data,
            callback_group=m_cb_group,
        )

        # self.timer: Timer = self.create_timer(
        #     timer_period_sec=self.timer_period,
        #     callback=self.timer_callback,
        #     callback_group=m_cb_group,
        # )

        # self.plc_msg: ApiMsg[PlcRtgStatus] | None = None
        self.last_p_t = time.perf_counter()
        self.count = 0

    def timer_callback(self, plc_msg: ApiMsg[PlcRtgStatus]):
        # if self.plc_msg is None:
        #     return
        if plc_msg.data is None:
            return
        
        # plc_msg: ApiMsg[PlcRtgStatus] = self.plc_msg
        id: int = self.config.id
        msg: PlcMsg = plc_utils.zmq_to_ros(plc_msg.data)
        msg.plc_id = id
        msg.source_timestamp = plc_msg.timestamp

        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = f"plc_frame_{id}"
        msg.header = msg_header

        self.publisher.publish(msg)

 
        t = time.perf_counter()
        if (dt:=t-self.last_p_t) > (self.timer_period+0.005):
            # print(f"{self.count} {dt}") # 判断plc延迟输出
            self.count = 0
        else:
            self.count += 1
        self.last_p_t = t
