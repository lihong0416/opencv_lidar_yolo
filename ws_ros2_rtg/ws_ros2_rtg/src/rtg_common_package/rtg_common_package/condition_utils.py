from sensor_device_interfaces.msg import PlcMsg


def is_auto_mode(plc_info: PlcMsg) -> bool:
    return plc_info.ctrl_mode_auto


def is_trolley_on_lane(plc_info: PlcMsg) -> bool:
    return plc_info.trolley_pos < 2.5


def is_trolley_on_stack(plc_info: PlcMsg) -> bool:
    return plc_info.trolley_pos > 2.5


def is_hoist_raising(plc_info: PlcMsg) -> bool:
    return plc_info.hoist_velocity > 0


def is_hoist_lowering(plc_info: PlcMsg) -> bool:
    return plc_info.hoist_velocity < 0


def is_carry_container(plc_info: PlcMsg) -> bool:
    return plc_info.spreader_lock
