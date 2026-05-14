import threading
from rtg_common_package.base.imu_base import ImuData
from rtg_imu_package.devices.aceinna.aceinna_device import AceinnaDevice
from rtg_dao_package.entity_manager import ImuDao
from rtg_dao_package.entity import ImuConfig
from rtg_dao_package.enums import ImuMakerEnum


def read_with_timeout(device: AceinnaDevice, timeout=2) -> ImuData | None:
    """
    在独立线程中执行 device.read_data()，
    如果超过指定秒数没有返回，则认为超时。
    """
    result = {}

    def target():
        try:
            result["data"] = device.read_data()
        except Exception as e:
            result["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        print(f"⚠️ 设备 {device.config.name} 读取超时 ({timeout}s)")
        return None
    return result.get("data")


def test_aceinna_device():
    imu_dao: ImuDao = ImuDao()
    aceinna_device_config_list: list[ImuConfig] = imu_dao.filter_all_by(maker=ImuMakerEnum.ACEINNA)
    assert len(aceinna_device_config_list) == 1
    print(f"成功获取IMU设备配置, len:{len(aceinna_device_config_list)}")

    for config in aceinna_device_config_list:
        device = AceinnaDevice(config)
        device.connect()
        assert device.is_connected
        print(f"✅ 成功连接IMU设备: {device.config.name}")

        data = read_with_timeout(device, timeout=3)
        assert data is not None, f"读取 IMU 数据超时: {device.config.name}"
        print(f"✅ 成功读取数据: {data}")

        device.close()
        assert not device.is_connected
        print(f"✅ 成功断开IMU设备: {device.config.name}")
        print("=" * 40)