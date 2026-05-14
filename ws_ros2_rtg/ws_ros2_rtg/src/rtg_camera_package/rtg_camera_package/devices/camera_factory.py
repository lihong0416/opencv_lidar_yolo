from rtg_common_package.base.camera_base import CameraBase
from .axis.axis_device import AxisDevice
from .hikvision.hv_device import HVDevice
from rtg_dao_package.entity import CameraConfig
from rtg_dao_package.enums import CameraDeviceMakerEnum


class CameraFactory:
    @staticmethod
    def Create(config: CameraConfig) -> CameraBase | None:
        try:
            match config.maker:
                case CameraDeviceMakerEnum.HIKVISION:
                    return HVDevice(config=config)
                case CameraDeviceMakerEnum.AXIS:
                    return AxisDevice(config=config)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"Factory create camera error: {e}")
            return None
