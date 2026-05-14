import time

from rtg_camera_package.devices.hikvision.hv_device import HVDevice
from rtg_dao_package.entity_manager import CameraDao
from rtg_dao_package.entity import CameraConfig
from rtg_dao_package.enums import CameraDeviceMakerEnum

def test_device_open():
    device_config = CameraConfig()
    device_config.id = 55
    device_config.ip = "10.142.54.73"
    device_config.username = "admin"
    device_config.password = "Tianji#HK2025"

    device = HVDevice(device_config)

    device.open()
    assert device.is_opened is True
    print(f"成功打开相机设备: {device.config.name}")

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




def test_hv_device():
    cam_dao: CameraDao = CameraDao()
    hv_device_config_list: list[CameraConfig] = cam_dao.filter_all_by(maker=CameraDeviceMakerEnum.HIKVISION)
    assert len(hv_device_config_list) == 19
    print(f"成功获取相机设配配置,len:{len(hv_device_config_list)}")

    hv_device_list: list[HVDevice] = []
    for device_config in hv_device_config_list:
        hv_device_list.append(HVDevice(device_config))
    assert len(hv_device_list) == len(hv_device_config_list)
    print(f"成功创建相机设备,len:{len(hv_device_list)}")

    print("=========================================")
    for device in hv_device_list:
        device.open()
        assert device.is_opened is True
        print(f"成功打开相机设备: {device.config.name}")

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