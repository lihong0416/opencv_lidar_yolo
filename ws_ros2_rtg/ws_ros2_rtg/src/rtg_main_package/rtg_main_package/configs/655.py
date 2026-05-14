"""
654设备配置
"""

from algorithms_package.configs.algl_config_base import FitterConfig, ControllerConfig, MainPkgConfig

# 创建配置实例

fitter_config = FitterConfig()
controller_config = ControllerConfig()

# 655设备 - 20英尺集装箱配置
fitter_config.SPREADER_20_CONFIG = {
    'FIXED_LU_CAMERA': [1055, 513],
    'FIXED_LD_CAMERA': [1041, 531], 
    'FIXED_RU_CAMERA': [927, 480],
    'FIXED_RD_CAMERA': [957, 507],
    'CONTAINER_HEIGHT': 2.6 
}

# 655设备 - 40英尺集装箱配置
fitter_config.SPREADER_40_CONFIG = {
    'FIXED_LU_CAMERA': [1051, 509],
    'FIXED_LD_CAMERA': [1041, 535], 
    'FIXED_RU_CAMERA': [947, 468],
    'FIXED_RD_CAMERA': [970, 505],
    'CONTAINER_HEIGHT': 2.9
}

# 655设备 - 自动对位行位置配置
controller_config.AUTO_ALIGNMENT_ROWS = [0.450, 3.650, 6.310, 9.254, 12.080, 15.000, 17.760]

# 导出配置对象
config: MainPkgConfig = MainPkgConfig(
    ALIGNMENT_ROW_POS = [0.450, 3.650, 6.310, 9.254, 12.080, 15.000, 17.760],
    STANDAR_ROW_POS = [0.400, 3.543-0.06, 6.383-0.06, 9.223-0.04, 12.063-0.04, 14.903-0.04, 17.743-0.03],
    FITTER_CONFIG=fitter_config,
    CONTROL_CONFIG=controller_config,
    HOIST_TOP_STOP_HEIGHT=20.80,
    GANTRY_VEL_MAX = 1.4,
    GANTRY_ACC_MAX = 0.14,
    GANTRY_DEC_MAX = 0.14,
    SKEW_POS_ZERO = 517
)
