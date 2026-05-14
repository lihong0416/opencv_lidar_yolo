from enum import Enum

#region Device Maker

class CameraDeviceMakerEnum(Enum):
    HIKVISION = 1
    AXIS = 2

class LidarDeviceMakerEnum(Enum):
    LIVOX = 1
    PAVO2 = 2

class LaserSensorMakerEnum(Enum):
    SICK = 1
    PAVO2 = 2

class ImuMakerEnum(Enum):
    ACEINNA = 1

class RtkMakerEnum(Enum):
    BDSTAR = 1

class LivoxRosDriverEnum(Enum):
    LIVOX_ROS2_DRIVER = 1
    LIVOX_ROS_DRIVER2 = 2

#endregion


#region Device Parameter

class CameraParameterEnum(Enum):
    FPS = 1
    RESOLUTION = 2

#endregion


class DeviceTypeEnum(Enum):
    CAMERA = 1
    LIDAR = 2
    LASER = 3
    IMU = 4
    RTK = 5
    PLC = 6

# class RtgComponentTypeEnum(Enum):
#     SPREADER = 1
#     TROLLEY = 2
#     GANTRY = 3
#     GRIDER = 4


class ActionTypeEnum(Enum):
    DETECT = 1
    CLASSIFY = 2
    SEGMENT = 3,
    POSE = 4,
    OCR = 5

class CameraResolutionEnum(Enum):
    HD_720P = 1
    FHD_1080P = 2
    QHD_1440P = 3
    UHD_2160P = 4