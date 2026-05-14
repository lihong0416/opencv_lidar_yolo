"""
654设备配置
"""

from algorithms_package.configs.algl_config_base import FitterConfig, ControllerConfig, MainPkgConfig

# 创建配置实例

fitter_config = FitterConfig()
controller_config = ControllerConfig()

# 653设备 - 20英尺集装箱配置
fitter_config.SPREADER_20_CONFIG = {
    'FIXED_LU_CAMERA': [933, 617],
    'FIXED_LD_CAMERA': [935, 527],
    'FIXED_RU_CAMERA': [1000, 566],
    'FIXED_RD_CAMERA': [996, 515],
    'CONTAINER_HEIGHT': 2.6
}

# 653设备 - 40英尺集装箱配置
fitter_config.SPREADER_40_CONFIG = {
    'FIXED_LU_CAMERA': [921, 617],
    'FIXED_LD_CAMERA': [923, 533],
    'FIXED_RU_CAMERA': [1000, 564],
    'FIXED_RD_CAMERA': [998, 521],
    'CONTAINER_HEIGHT': 2.9
}

# 653设备 - 自动对位行位置配置
controller_config.AUTO_ALIGNMENT_ROWS = [0.450, 3.650, 6.310, 9.254, 12.080, 15.000, 17.760]

# 导出配置对象
config: MainPkgConfig = MainPkgConfig(
    ALIGNMENT_ROW_POS = [0.450, 3.650, 6.310, 9.254, 12.080, 15.000, 17.760],
    STANDAR_ROW_POS = [0.400, 3.73-0.14, 6.57-0.14, 9.41-0.14, 12.25-0.14, 15.09-0.14, 17.93-0.14],
    FITTER_CONFIG=fitter_config,
    CONTROL_CONFIG=controller_config,
    HOIST_TOP_STOP_HEIGHT=21.10,
    GANTRY_VEL_MAX = 1.4,
    GANTRY_ACC_MAX = 0.14,
    GANTRY_DEC_MAX = 0.14
)
