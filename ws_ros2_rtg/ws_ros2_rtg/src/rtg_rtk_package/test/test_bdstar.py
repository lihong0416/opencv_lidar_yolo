from rtg_rtk_package.devices.bdstar.bdstar_device import BDStarDevice
from rtg_dao_package.entity_manager import RtkDao
from rtg_dao_package.entity import RtkConfig
from rtg_dao_package.enums import RtkMakerEnum
import pynmea2


def test_bdstar_device():
    rtk_dao: RtkDao = RtkDao()
    bdstar_device_config_list: list[RtkConfig] = rtk_dao.filter_all_by(maker=RtkMakerEnum.BDSTAR)
    assert len(bdstar_device_config_list) == 1
    print(f"成功获取RTK设配配置,len:{len(bdstar_device_config_list)}")

    bdstar_device_list: list[BDStarDevice] = []
    for device_config in bdstar_device_config_list:
        bdstar_device_list.append(BDStarDevice(device_config))
    assert len(bdstar_device_list) == len(bdstar_device_config_list)
    print(f"成功创建RTK设备,len:{len(bdstar_device_list)}")

    print("=========================================")
    for device in bdstar_device_list:
        device.connect()
        assert device.is_connected is True
        print(f"成功连接RTK设备: {device.config.name}")

        data: pynmea2.QuerySentence | None = device.read_data()
        assert data is not None
    
        device.close()
        assert device.is_connected is False
        print(f"成功断开RTK设备: {device.config.name}")
        print("=========================================")