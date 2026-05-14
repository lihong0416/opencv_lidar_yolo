from turtle import right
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
    DEBUG=True,
    LOG_SAVE_DIR=f"./node_logs/algl_side_safety_node/debug_data/",
    LOG_SINK=f"./node_logs/algl_side_safety_node/algl_side_safety_node.log",
    LOG_LEVEL="INFO",
    CLASS_COLOR=class_colors,
    
    # 防压导板检测配置
    FYA_DAOBA_CONFIG={
        # 检测区域配置
        'small_area': [1050, 800, 2450, 800, 2450, 1200, 1050, 1200],   # 只包含电气房侧20尺集装箱对应的导板
        'big_area': [0, 800, 3530, 800, 3530, 1200, 0, 1200],            # 包含电气房侧所有导板
        
        # 高箱配置
        'tall_container': {
            'obj_h': 5.0,           # 吊具下降到 obj_h 时,集装箱底面接近长导板，下降到该高度时开启检测
            'offset_param': [-100, 224, 321.6]      # 用于计算: 吊具上两个梯子下边缘中心点连线的中心点到集装箱下边缘之间的像素距离
        },
        
        # 普通箱配置
        'normal_container': {
            'obj_h': 4.7,           # 吊具下降到 obj_h 时,集装箱底面接近长导板，下降到该高度时开启检测
            'offset_param': [-7.143, 145.286, 293]      # 用于计算: 吊具上两个梯子下边缘中心点连线的中心点到集装箱下边缘之间的像素距离, 348
        },
        
        # 通用配置
        'power_thresh': 16,         # 像素距离阈值：超过该值，动力房侧导板不安全, 40
        'long_daoban_w': 200,       # 长导板检测框宽度阈值，检测框宽度大于该值即为长导板
        'long_daoban_h': 30,        # 长导板检测框高度阈值, 22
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
            26: [1305, 2560],
            27: [0, 1340],
            28: [0, 0]
        },
        "40f":{
            25: [1300, 2560],  
            26: [0, 2560], # 整片区域不能出现集卡车头
            27: [0, 2560], # 整片区域不能出现集卡车头
            28: [0, 1270]
        },
        "45f": {
            25: [850, 2560],  
            26: [0, 2560], # 整片区域不能出现集卡车头
            27: [0, 2560], # 整片区域不能出现集卡车头
            28: [0, 1710]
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
        14: np.array([[0.0543948,  -0.998417,  0.0143262,   0.185582],
                      [-0.0259464, -0.0157558,  -0.999539,  0.0586863],
                      [0.998182,   0.053998, -0.0267619,  0.0781786],
                      [0.0,      0.0,      0.0,      1.0]], dtype=np.float32),
        15: np.array([[-0.231217,   -0.972504,   0.0278412,    0.144528],
                      [-0.0124335,  -0.0256606,   -0.999594,  0.00542796],
                      [0.972822,   -0.231469, -0.00615818,  -0.0433071],
                      [0.0,      0.0,      0.0,      1.0]], dtype=np.float32),
        16: np.array([[0.0832712,  -0.996503, 0.00692957, -0.0278438],
                      [0.0392188, -0.0036712,  -0.999224,  0.0222963],
                      [0.995755,  0.0834784,  0.0387763, -0.0217287],
                      [0.0,   0.0,    0.0,   1.0]], dtype=np.float32),
        17: np.array([[0.03209,  -0.999432, -0.0103578,  -0.104817],
                      [0.0180124,  0.0109398,  -0.999778,  0.0261373],
                      [0.999322,  0.0318963,  0.0183536,  0.0794122],
                      [0.0,   0.0,   0.0,   1.0]], dtype=np.float32),
    },

    LIFT_LIDAR_CONFIG = {
        # L14
        6: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.0942, -0.2760, -0.5070], dtype=np.float64),
            LL_BACK=np.array([3.8406, -0.2760, -0.5070], dtype=np.float64),
            RU_FRONT=np.array([1.0942, -2.6050, 0.3360], dtype=np.float64),
            RU_BACK=np.array([3.8406, -2.6050, 0.3360], dtype=np.float64),
            EXTRINSIC=np.array(
                [
                    [0.99933898, 0.03619514, 0.00339008, 0.00000000],
                    [-0.03620404, 0.99934101, 0.00260242, 0.00000000],
                    [-0.00329365, -0.00272344, 0.99999088, 0.00000000],
                    [0.00000000, 0.00000000, 0.00000000, 1.00000000]
                ],
                dtype=np.float64
            ),
            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=2,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            # 绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
        # L15
        7: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.0942, 0.0, -0.5156], dtype=np.float64),
            LL_BACK=np.array([3.7689, -0.4, -0.5156], dtype=np.float64),
            RU_FRONT=np.array([1.3020, 0.0, 0.4160], dtype=np.float64),
            RU_BACK=np.array([3.7689, -0.4, 0.4160], dtype=np.float64),
            EXTRINSIC=np.array(
                [
                    [0.99997127, 0.00651507, 0.00387272, 0],
                    [-0.00648039, 0.99993938, -0.00890138, 0],
                    [-0.00393048, 0.00887603, 0.99995291, -0.06182450],
                    [0.00000000, 0.00000000, 0.00000000, 1.00000000]
                ],
                dtype=np.float64
            ),
            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=2,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            # 绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
        # L16
        8: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.1372, 0.4570, -0.3615], dtype=np.float64),
            LL_BACK=np.array([3.7329, 0.4570, -0.3615], dtype=np.float64),
            RU_FRONT=np.array([1.1372, -0.050, 0.4260], dtype=np.float64),
            RU_BACK=np.array([3.7329, -0.050, 0.4260], dtype=np.float64),
            EXTRINSIC=np.array(
                [
                    [0.99949861, -0.02382063, -0.02085870, 0],
                    [0.02406139, 0.99964583, 0.01136866, 0],
                    [0.02058050, -0.01186485, 0.99971777, -0.04284981],
                    [0.00000000, 0.00000000, 0.00000000, 1.00000000]
                ],
                dtype=np.float64
            ),
            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=2,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            # 绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
        # L17
        9: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.0942, 1.520, -0.4055], dtype=np.float64),
            LL_BACK=np.array([3.7917, 1.520, -0.4055], dtype=np.float64),
            RU_FRONT=np.array([1.0942, 0.320, 0.4390], dtype=np.float64),
            RU_BACK=np.array([3.7917, 0.320, 0.4390], dtype=np.float64),
            EXTRINSIC=np.array(
                [
                    [0.99983150, 0.00519069, 0.01760659, 0],
                    [-0.00535147, 0.99994433, 0.00909717, 0],
                    [-0.01755839, -0.00918985, 0.99980360, 0.12308633],
                    [0.00000000, 0.00000000, 0.00000000, 1.00000000]
                ],
                dtype=np.float64
            ),
            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=2,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            # 绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
    },

    # 车板高度检测配置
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