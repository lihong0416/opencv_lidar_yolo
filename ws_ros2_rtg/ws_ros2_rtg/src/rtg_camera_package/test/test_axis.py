import time
from rtg_camera_package.devices.axis.axis_device import AxisDevice
from rtg_dao_package.entity_manager import CameraDao
from rtg_dao_package.entity import CameraConfig, CameraParameter
from rtg_dao_package.enums import CameraDeviceMakerEnum, CameraParameterEnum, DeviceTypeEnum



def test_axis_device():
    cam_dao: CameraDao = CameraDao()
    axis_device_config_list: list[CameraConfig] = cam_dao.filter_all_by(maker=CameraDeviceMakerEnum.AXIS)
    assert len(axis_device_config_list) == 4
    print(f"成功获取相机设配配置,len:{len(axis_device_config_list)}")

    axis_device_list: list[AxisDevice] = []
    for device_config in axis_device_config_list:
        axis_device_list.append(AxisDevice(device_config))
    assert len(axis_device_list) == len(axis_device_config_list)
    print(f"成功创建相机设备,len:{len(axis_device_list)}")

    print("=========================================")
    for device in axis_device_list:
        device.open()
        assert device.is_opened is True
        print(f"成功打开相机设备: {device.config.name}")

        # device.connect()
        # assert device.is_connected is True
        # print(f"成功连接相机设备: {device.config.name}")

        device.start_grab()
        time.sleep(5)
        assert device.is_grabbing is True
        print(f"成功开始抓取相机设备: {device.config.name}")

        time.sleep(1)
        assert len(device.cache) > 0
        print(f"{device.config.name}缓存长度:{len(device.cache)}")

        device.retry()
        time.sleep(5)
        assert device.is_grabbing is True

        time.sleep(1)
        assert len(device.cache) > 0
        print(f"{device.config.name}缓存长度:{len(device.cache)}")

        device.stop_grab()
        assert device.is_grabbing is False
        print(f"成功停止抓取相机设备: {device.config.name}")

        device.close()
        assert device.is_opened is False
        print(f"成功关闭相机设备: {device.config.name}")

        # device.disconnect()
        # assert device.is_connected is False
        # print(f"成功断开相机设备: {device.config.name}")
        print("=========================================")