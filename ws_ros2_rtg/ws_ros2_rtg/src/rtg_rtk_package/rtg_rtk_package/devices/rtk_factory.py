from rtg_common_package.base.rtk_base import RtkBase
from rtg_dao_package.entity import RtkConfig
from rtg_dao_package.enums import RtkMakerEnum
from .bdstar.bdstar_device import BDStarDevice


class RtkFactory:
    @staticmethod
    def Create(config: RtkConfig) -> RtkBase:
        match config.maker:
            case RtkMakerEnum.BDSTAR:
                return BDStarDevice(config)
