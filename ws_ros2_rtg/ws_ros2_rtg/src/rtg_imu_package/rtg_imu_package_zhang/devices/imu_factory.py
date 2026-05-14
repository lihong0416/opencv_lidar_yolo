from rtg_common_package.base.imu_base import ImuBase
from rtg_dao_package.entity import ImuConfig
from rtg_dao_package.enums import ImuMakerEnum
from .aceinna.aceinna_device import AceinnaDevice


class ImuFactory:
    @staticmethod
    def Create(config: ImuConfig) -> ImuBase:
        match config.maker:
            case ImuMakerEnum.ACEINNA:
                return AceinnaDevice(config)
