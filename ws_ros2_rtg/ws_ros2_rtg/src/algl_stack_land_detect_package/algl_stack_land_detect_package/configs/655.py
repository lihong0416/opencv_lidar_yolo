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
            'LD': [1050, 511],
            'RD': [1049, 530],
            'RU': [904, 515],
            'LU': [900, 515],
        }
    ),

    FITTER_CONFIG = FitterConfig(
        SPREADER_20_CONFIG = {
            'FIXED_LU_CAMERA': [1055, 513],
            'FIXED_LD_CAMERA': [1041, 531], 
            'FIXED_RU_CAMERA': [927, 480],
            'FIXED_RD_CAMERA': [957, 507],
            'CONTAINER_HEIGHT': 2.6
        },
        SPREADER_40_CONFIG = {
            'FIXED_LU_CAMERA': [1051, 509],
            'FIXED_LD_CAMERA': [1041, 535], 
            'FIXED_RU_CAMERA': [947, 468],
            'FIXED_RD_CAMERA': [970, 505],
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
        OCCLUSION_THRESHOLD=0.7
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
        OCCLUSION_THRESHOLD=0.5
    )

)