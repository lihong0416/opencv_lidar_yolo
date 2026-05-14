"""
653设备配置
"""

from algorithms_package.configs.algl_config_base import FitterConfig, ControllerConfig, MainPkgConfig

# 创建配置实例
fitter_config = FitterConfig()
controller_config = ControllerConfig()

# 653设备 - 20英尺集装箱配置
fitter_config.SPREADER_20_CONFIG = {
    'FIXED_LU_CAMERA': [954, 553],
    'FIXED_LD_CAMERA': [955, 530],
    'FIXED_RU_CAMERA': [983, 549],
    'FIXED_RD_CAMERA': [978, 529],
    'CONTAINER_HEIGHT': 2.6
}

# 653设备 - 40英尺集装箱配置
fitter_config.SPREADER_40_CONFIG = {
    'FIXED_LU_CAMERA': [946, 546],
    'FIXED_LD_CAMERA': [944, 527],
    'FIXED_RU_CAMERA': [988, 541],
    'FIXED_RD_CAMERA': [987, 528],
    'CONTAINER_HEIGHT': 2.9
}

# 653设备 - 自动对位行位置配置
controller_config.AUTO_ALIGNMENT_ROWS = [0.450, 3.650, 6.310, 9.254, 12.080, 15.000, 17.760]

# 导出配置对象
config: MainPkgConfig = MainPkgConfig(
    ALIGNMENT_ROW_POS = [0.450, 3.650, 6.310, 9.254, 12.080, 15.000, 17.760],
    STANDAR_ROW_POS = [0.400, 3.543-0.06, 6.383-0.06, 9.223-0.06, 12.063-0.06, 14.903-0.06, 17.743-0.06],
    FITTER_CONFIG=fitter_config,
    CONTROL_CONFIG=controller_config,
    HOIST_TOP_STOP_HEIGHT=20.86,
    GANTRY_VEL_MAX = 1.4,
    GANTRY_ACC_MAX = 0.14,
    GANTRY_DEC_MAX = 0.14
)