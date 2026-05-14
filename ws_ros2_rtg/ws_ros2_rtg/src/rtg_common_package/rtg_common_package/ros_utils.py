from typing import Callable
from rclpy.publisher import Publisher
from rclpy.subscription import Subscription
from rclpy.qos import QoSProfile
from rclpy.node import Node
from typing import TypeVar
from rclpy.callback_groups import CallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.qos import qos_profile_sensor_data

MsgT = TypeVar("MsgT")


def copy_qos(qos: QoSProfile) -> QoSProfile:
    return QoSProfile(
        history=qos.history,
        depth=qos.depth,
        reliability=qos.reliability,
        durability=qos.durability,
        deadline=qos.deadline,
        lifespan=qos.lifespan,
        liveliness=qos.liveliness,
        liveliness_lease_duration=qos.liveliness_lease_duration,
        avoid_ros_namespace_conventions=qos.avoid_ros_namespace_conventions,
    )


def init_msg_subscriber(
    node: Node,
    msg_type: type[MsgT],
    topic: str,
    cb: Callable[[MsgT], None],
    qos: QoSProfile | int = qos_profile_sensor_data,
    depth=1,
    cb_group: CallbackGroup | None = None,
) -> Subscription:
    if isinstance(qos, QoSProfile):
        qos = copy_qos(qos)
        qos.depth = depth

    return node.create_subscription(
        msg_type=msg_type,
        topic=topic,
        callback=cb,
        callback_group=cb_group or MutuallyExclusiveCallbackGroup(),
        qos_profile=qos,
    )


def init_msg_publisher(
    node: Node,
    msg_type: type[MsgT],
    topic: str,
    qos: QoSProfile | int = qos_profile_sensor_data,
    depth=1,
    cb_group: CallbackGroup | None = None,
) -> Publisher:
    if isinstance(qos, QoSProfile):
        qos = copy_qos(qos)
        qos.depth = depth

    return node.create_publisher(
        msg_type=msg_type,
        topic=topic,
        callback_group=cb_group or MutuallyExclusiveCallbackGroup(),
        qos_profile=qos,
    )
