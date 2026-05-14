from rtg_camera_package.ros2.camera_receiver import CameraReceiver

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rtg_common_package import plc_utils
from rtg_common_package.data_objects.api_msg import PlcRtgStatus, GantryPositionData, StackLandPosition, TruckLandPosition
from rtg_common_package.event import Rtg_event_bus, PlcUpdateEvent, GantryPositionUpdateEvent, StackLandPositionUpdateEvent, TruckLandPositionUpdateEvent
from rtg_dao_package.entity import PlcConfig
from rtg_dao_package.entity_manager import PlcDao
from sensor_device_interfaces.msg._plc_msg import PlcMsg 
from rtg_algorithm_interfaces.msg import GantryPosMsg, StackLandDetMsg, TruckLandPos
from rclpy.qos import qos_profile_sensor_data
import traceback
from typing import Optional
import pickle
import time

