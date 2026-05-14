import numpy as np
import random
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig, SideSafetyLiftLidarConfig

# 锁钮：lock_button,导板：guide，锁孔：keyhole，外集卡导板：outside_guide, target, ladder, corner
class_name = ['lock_button', 'guide', 'keyhole', 'outside_guide', 'target', 'ladder', 'corner']
class_colors = {}
for item in class_name:
    class_colors[item] = (
        random.randint(0, 255),
        random.randint(0, 255),
        random.randint(0, 255)
    )


config: AlglSideSafetyConfig = AlglSideSafetyConfig(
    DEBUG=False,
    LOG_SAVE_DIR=f"./node_logs/algl_side_safety_node/debug_data/",
    LOG_SINK=f"./node_logs/algl_side_safety_node/algl_side_safety_node.log",
    LOG_LEVEL="INFO",
    CLASS_COLOR=class_colors,
    
    # 防压导板检测配置
    FYA_DAOBA_CONFIG={
        # 检测区域配置
        'small_area': [1050, 880, 2450, 880, 2450, 1200, 1050, 1200],   # 只包含电气房侧20尺集装箱对应的导板
        'big_area': [0, 880, 3530, 880, 3530, 1200, 0, 1200],            # 包含电气房侧所有导板
        
        # 高箱配置
        'tall_container': {
            'obj_h': 5.0,           # 吊具下降到 obj_h 时,集装箱底面接近长导板，下降到该高度时开启检测
            'offset_param': [100, 98, 327.4]      # 用于计算: 吊具上两个梯子下边缘中心点连线的中心点到集装箱下边缘之间的像素距离
        },
        
        # 普通箱配置
        'normal_container': {
            'obj_h': 4.7,           # 吊具下降到 obj_h 时,集装箱底面接近长导板，下降到该高度时开启检测
            'offset_param': [-7.143, 131.286, 294.2]      # 用于计算: 吊具上两个梯子下边缘中心点连线的中心点到集装箱下边缘之间的像素距离
        },
        
        # 通用配置
        'power_thresh': 25,         # 像素距离阈值：超过该值，动力房侧导板不安全
        'long_daoban_w': 200,       # 长导板检测框宽度阈值，检测框宽度大于该值即为长导板
        'long_daoban_h': 30,        # 长导板检测框高度阈值
        'angle': 2,                 # 集装箱偏转与集卡停放偏转的最大容忍角度
    },
    
    # 相机内参配置
    CAMERA_CONFIG={
        'C2': {
            'matrix': np.array([[2.37430926e+03, 0.00000000e+00, 1.89364382e+03],
                               [0.00000000e+00, 2.37617164e+03, 1.04126207e+03],
                               [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]], dtype=np.float32),
            'dist_coeffs': np.array([[-4.41075573e-01, 2.66175603e-01, 4.11806547e-05, -6.62017879e-05, -1.00636169e-01]], dtype=np.float32)
        },
        'C22': {
            'matrix': np.array([[2.36887290e+03, 0.00000000e+00, 1.88868427e+03],
                               [0.00000000e+00, 2.36961677e+03, 1.05215911e+03],
                               [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]], dtype=np.float32),
            'dist_coeffs': np.array([[-0.32, 0.08, 0, 0, 0]], dtype=np.float32)
        }
    },

    # 按吊具尺寸，区分C14-C17相机的车头防砸范围
    TRUCK_CABIN_SMASH_CONFIG={
        "20f":{
            25: [0, 0],  # 不考虑防砸
            26: [1220, 2560],
            27: [0, 1340],
            28: [0, 0]
        },
        "40f":{
            25: [1200, 2560],  
            26: [0, 2560], # 整片区域不能出现集卡车头
            27: [0, 2560], # 整片区域不能出现集卡车头
            28: [0, 1340]
        },
        "45f": {
            25: [850, 2560],  
            26: [0, 2560], # 整片区域不能出现集卡车头
            27: [0, 2560], # 整片区域不能出现集卡车头
            28: [0, 1660]
        }
    },

     # 侧面车头防砸集卡后视镜余量
    TRUCK_CABIN_SMASH_MARGIN = {
        "left": {25:0, 26:0, 27:-240, 28:-240},
        "right": {25:240, 26:240, 27:0, 28:0},
        "none": {25:240, 26:240, 27:-240, 28:-240}
    },

    # 不同传感器点云与图像转换参数
    POINTS_IMG_TRANSFORM_MATRICES = {
        14: np.array([[-0.0322582, -0.9994, 0.0126043, 0.14937],
                      [0.000483657, -0.0126264, -0.99992, 0.00238252],
                      [0.999479, -0.0322495, 0.000890991, 0.066374],
                      [0.0,      0.0,      0.0,      1.0]], dtype=np.float32),
        15: np.array([[0.0386766, -0.999207, -0.00948608, 0.0175358],
                      [0.153404, 0.015318, -0.988045, -0.214393],
                      [0.987406, 0.036759, 0.153875, 0.0111986],
                      [0.0,      0.0,      0.0,      1.0]], dtype=np.float32),
        16: np.array([[0.0326069, -0.999445, 0.00679539, -0.0685817],
                      [0.0283762, -0.0058705, -0.99958, -0.0521123],
                      [0.999065, 0.032786, 0.0281693, 0.0686384],
                      [0.0,   0.0,    0.0,   1.0]], dtype=np.float32),
        17: np.array([[-0.0425263, -0.998755, 0.0260702, -0.101426],
                      [0.0160946, -0.0267752, -0.999512, 0.0209006],
                      [0.998965, -0.0420859, 0.0172135, 0.181164],
                      [0.0,   0.0,   0.0,   1.0]], dtype=np.float32),
    },

    LIFT_LIDAR_CONFIG = {
        # L14
        6: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.51, -0.3530, -0.4520], dtype=np.float64),
            LL_BACK =np.array([2.42, -0.3530, -0.4520], dtype=np.float64),
            RU_FRONT=np.array([1.51, -0.7530, 0.3360], dtype=np.float64),
            RU_BACK =np.array([2.42, -0.7530, 0.3360], dtype=np.float64),

            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=6,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            #绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
        # L15
        7: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([2.0480, 0.5910, -0.2090], dtype=np.float64),
            LL_BACK =np.array([2.8420, 0.5910, -0.2090], dtype=np.float64),
            RU_FRONT=np.array([2.0480, -0.6450, 0.4160], dtype=np.float64),
            RU_BACK =np.array([2.8420, -0.6450, 0.4160], dtype=np.float64),

            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=6,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            #绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
        # L16
        8: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.9230, 0.6510, -0.1510], dtype=np.float64),
            LL_BACK =np.array([2.7420, 0.6510, -0.1510], dtype=np.float64),
            RU_FRONT=np.array([1.9230, -0.7630, 0.4260], dtype=np.float64),
            RU_BACK =np.array([2.7420, -0.7630, 0.4260], dtype=np.float64),

            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=6,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            #绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
        # L17
        9: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.2930, 1.5570, -0.3040], dtype=np.float64),
            LL_BACK =np.array([2.4800, 1.5570, -0.3040], dtype=np.float64),
            RU_FRONT=np.array([1.2930, 0.3140, 0.2390], dtype=np.float64),
            RU_BACK =np.array([2.4800, 0.3140, 0.2390], dtype=np.float64),

            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=6,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            #绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
    },

    TRUCK_BED_HEIGHT_CONFIG={
        # 设备法向量配置
        "device_normals": {
            "device_default": {
                "normal": [0.9996810327979005, 0.0027139553942264554, 0.02510910413059768],
                "max_theta": 17.060067862472092,
                "bbox": {
                    "xmin": 1.0,
                    "xmax": 1.5,
                    "ymin": -5.13100004196167,
                    "ymax": 19.75200080871582,
                    "zmin": 0.0,
                    "zmax": 1.0
                }
            },
            "ground_device6": {
                "normal": [0.0, 0.0, 1.0],
                "D": 1.5646056473664263
            },
            "ground_device7": {
                "normal": [0.0, 0.0, 1.0],
                "D": 1.4162804141854897
            },
            "ground_device8": {
                "normal": [0.0, 0.0, 1.0],
                "D": 1.3934276635317377
            },
            "ground_device9": {
                "normal": [0.0, 0.0, 1.0],
                "D": 1.5178558032770368
            }
        },
        # 每个雷达的检测配置
        "lidar_configs": {
            6: {  
                "normal_radius": 0.3,
                "normal_max_nn": 50,
                "theta_deg": 15,
                "x_max": 2.0,
                "connect_radius": 0.1,
                "min_yz_area": 0.1,
                "bottom_height": 0.03,
            },
            7: { 
                "normal_radius": 0.3,
                "normal_max_nn": 50,
                "theta_deg": 12,
                "x_max": 2.0,
                "connect_radius": 0.07,
                "min_yz_area": 0.1,
                "bottom_height": 0.03,
            },
            8: { 
                "normal_radius": 0.3,
                "normal_max_nn": 50,
                "theta_deg": 12,
                "x_max": 2.0,
                "connect_radius": 0.07,
                "min_yz_area": 0.1,
                "bottom_height": 0.03,
            },
            9: { 
                "normal_radius": 0.3,
                "normal_max_nn": 50,
                "theta_deg": 15,
                "x_max": 2.0,
                "connect_radius": 0.1,
                "min_yz_area": 0.1,
                "bottom_height": 0.03,
            },
        },
    }
)