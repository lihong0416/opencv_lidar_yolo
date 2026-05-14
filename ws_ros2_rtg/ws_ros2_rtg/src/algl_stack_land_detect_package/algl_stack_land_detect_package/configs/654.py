from algorithms_package.configs.algl_config_base import AlglStackLandDetectConfig, StackLandLineDetectConfig, FitterConfig, StackLandLaserConfig, StackLandLaserRoiConfig

config = AlglStackLandDetectConfig(
    DEBUG = False,
    LOG_SAVE_DIR= f'./debug_img_save',
    LOG_SINK= f"./node_logs/algl_stack_land_detect_node/algl_stack_land_detect_node.log",
    LOG_LEVEL="INFO",

    CAM_2_POS = {'15': 'LD',
                '16': 'RD',
                '17': 'RU',
                '18': 'LU'},

    LINE_DETECT_CONFIG = StackLandLineDetectConfig(
        DISTANCE_THRESHOLD = 200,
        OFFSET_CONFIG = {
            'LD': [933, 517],
            'RD': [993, 517],
            'RU': [993, 587],
            'LU': [932, 622],
        }
    ),

    FITTER_CONFIG = FitterConfig(
        SPREADER_20_CONFIG = {
            'FIXED_LU_CAMERA': [933, 617],
            'FIXED_LD_CAMERA': [935, 527],
            'FIXED_RU_CAMERA': [1000, 566],
            'FIXED_RD_CAMERA': [996, 515],
            'CONTAINER_HEIGHT': 2.6
        },
        SPREADER_40_CONFIG = {
            'FIXED_LU_CAMERA': [921, 617],
            'FIXED_LD_CAMERA': [923, 533],
            'FIXED_RU_CAMERA': [1000, 564],
            'FIXED_RD_CAMERA': [998, 521],
            'CONTAINER_HEIGHT': 2.9
            }
    ),
    
    LASER_GANTRY_CONFIG = StackLandLaserConfig(   
        ROI_GROUP= {
            2.6: StackLandLaserRoiConfig(
                ROI_X=(2.95, 3.2),
                ROI_Y=(-0.2, 0.1),
            ),
            2.9: StackLandLaserRoiConfig(
                ROI_X=(3.25, 3.5),
                ROI_Y=(-0.2, 0.1),
            ),
        },
        DISTANCE_THRESHOLD=0.035,
        MAX_DIST=0.01,
        MIN_X_SPAN=0.5,
        CONTAINER_HEIGHT_ROI_X=(0, 4),
        CONTAINER_HEIGHT_ROI_Y=(-0.5, 0.5),
        CONTAINER_HEIGHT_THRESHOLD=3.2,
        OCCLUSION_RADIUS=0.12,
        OCCLUSION_ANGLE_SECTORS=36,
        OCCLUSION_THRESHOLD=0.9
    ),

    LASER_TROLLEY_CONFIG = StackLandLaserConfig(
        ROI_GROUP= {
            2.6: StackLandLaserRoiConfig(
                ROI_X=(3.1, 3.3),
                ROI_Y=(-0.2, 0.1),
            ),
            2.9: StackLandLaserRoiConfig(
                ROI_X=(3.4, 3.6),
                ROI_Y=(-0.2, 0.1),
            ),
        },
        DISTANCE_THRESHOLD=0.025,
        MAX_DIST=0.01,
        MIN_X_SPAN=0.5,
        CONTAINER_HEIGHT_ROI_X=(0, 4),
        CONTAINER_HEIGHT_ROI_Y=(-0.5, 0.5),
        CONTAINER_HEIGHT_THRESHOLD=3.2,
        OCCLUSION_RADIUS=0.12,
        OCCLUSION_ANGLE_SECTORS=36,
        OCCLUSION_THRESHOLD=0.9
    )
)