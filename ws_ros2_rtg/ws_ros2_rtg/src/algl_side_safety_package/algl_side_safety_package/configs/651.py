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
    DEBUG=False,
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
            'obj_h_min': 4.3,       # 新增检测下限，限定有效高度区间
            'offset_param': [35.71, 123.6, 322.6]      # 用于计算: 吊具上两个梯子下边缘中心点连线的中心点到集装箱下边缘之间的像素距离
        },
        
        # 普通箱配置
        'normal_container': {
            'obj_h': 4.7,           # 吊具下降到 obj_h 时,集装箱底面接近长导板，下降到该高度时开启检测
            'obj_h_min': 4.0,       # 新增检测下限，限定有效高度区间
            'offset_param': [-100, 198, 280.8]      # 用于计算: 吊具上两个梯子下边缘中心点连线的中心点到集装箱下边缘之间的像素距离, 348
        },
        
        # 通用配置
        'power_thresh': 18,         # 像素距离阈值：超过该值，动力房侧导板不安全, 40
        'long_daoban_w': 200,       # 长导板检测框宽度阈值，检测框宽度大于该值即为长导板
        'long_daoban_h': 28,        # 长导板检测框高度阈值, 完整高：34-36左右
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
            26: [1240-320, 2560],
            27: [0, 1343+320],
            28: [0, 0]
        },
        "40f":{
            25: [1463-320, 2560+320],  
            26: [0, 2560], # 整片区域不能出现集卡车头
            27: [0, 2560], # 整片区域不能出现集卡车头
            28: [0, 1000+320]
        },
        "45f": {
            25: [1134-320, 2560],  
            26: [0, 2560], # 整片区域不能出现集卡车头
            27: [0, 2560], # 整片区域不能出现集卡车头
            28: [0, 1520+320]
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
        14: np.array([[0.0240118,  -0.999704, 0.00417048,   0.164044],
                      [-0.0163184,  -0.004563,  -0.999857,  0.0433683],
                      [0.999578,    0.0239403, -0.0164227,    0.13116],
                      [0.0,      0.0,      0.0,      1.0]], dtype=np.float32),
        15: np.array([[-0.206548,    -0.978437, -1.31464e-05,    0.0819437],
                      [0.0227261,  -0.00478397,     -0.99973,    0.0455318],
                      [0.978172,    -0.206492,    0.0232245,    0.0512282],
                      [0.0,      0.0,      0.0,      1.0]], dtype=np.float32),
        16: np.array([[0.13285, -0.990824, 0.0248822, -0.146267],
                      [0.0416985, -0.019495,  -0.99894, 0.0384071],
                      [0.990258, 0.133747, 0.0387264, 0.0266796],
                      [0.0,   0.0,    0.0,   1.0]], dtype=np.float32),
        17: np.array([[0.0330206,  -0.998918, -0.0327627,  -0.136926],
                      [0.0127068,  0.0331976,  -0.999368,  0.0482302],
                      [0.999373,  0.0325834,  0.0137897, 0.0786932],
                      [0.0,   0.0,   0.0,   1.0]], dtype=np.float32),
    },

    LIFT_LIDAR_CONFIG = {
        # L14
        6: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.300, -0.360, -0.5070], dtype=np.float64),
            LL_BACK =np.array([3.8, -0.360, -0.5070], dtype=np.float64),
            RU_FRONT=np.array([1.300, -1.0, 0.4160], dtype=np.float64),
            RU_BACK =np.array([3.8, -1.0, 0.4160], dtype=np.float64),
            EXTRINSIC=np.array(
            [[ 0.99993196 ,0.00000000 ,0.01166545 ,0.00000000],
             [ -0.00013060 ,0.99993732 ,0.01119508 ,0.00000000],
             [ -0.01166472 ,-0.01119584 ,0.99986929 ,0.00000000],
             [ 0.00000000 ,0.00000000 ,0.00000000 ,1.00000000]],
                dtype=np.float32
            ),
            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=2,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            #绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
        # L15
        7: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.300, 0.0, -0.4], dtype=np.float64),
            LL_BACK =np.array([3.8, -0.6, -0.4], dtype=np.float64),
            RU_FRONT=np.array([1.300, 0.0, 0.4160], dtype=np.float64),
            RU_BACK =np.array([3.8, -0.6, 0.4160], dtype=np.float64),
            EXTRINSIC=np.array(
            [[ 0.99998277 ,0.00000000 ,-0.00587009 ,0.00000000],
             [ 0.00004998 ,0.99996375 ,0.00851439 ,0.00000000],
             [ 0.00586987 ,-0.00851453 ,0.99994652 ,0.00000000],
             [ 0.00000000 ,0.00000000 ,0.00000000 ,1.00000000]],
                dtype=np.float32
            ),
            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=2,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            #绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
        # L16
        8: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.30, 0.4570, -0.2010], dtype=np.float64),
            LL_BACK =np.array([3.8, 0.4570, -0.2010], dtype=np.float64),
            RU_FRONT=np.array([1.30, -0.0850, 0.4260], dtype=np.float64),
            RU_BACK=np.array([3.8, -0.0850, 0.4260], dtype=np.float64),
            EXTRINSIC=np.array(
            [[ 0.99999895 ,0.00000000 ,0.00144997 ,0.00000000],
             [ -0.00000279 ,0.99999815 ,0.00192381 ,0.00000000],
             [ -0.00144997 ,-0.00192381 ,0.99999710 ,0.00000000],
             [ 0.00000000 ,0.00000000 ,0.00000000 ,1.00000000]],
                dtype=np.float32
            ),
            BIN_SIZE_M=0.05,
            CONSECUTIVE_BINS=2,
            COUNT_THR=10,
            MAX_BINS_SCAN=500,
            #绘制图像的参数
            HIST_BINS=80,
            MAX_DRAW_BINS=200,
        ),
        # L17
        9: SideSafetyLiftLidarConfig(
            LL_FRONT=np.array([1.200, 1.220, -0.1500], dtype=np.float64),
            LL_BACK=np.array([3.8, 1.220, -0.1500], dtype=np.float64),
            RU_FRONT=np.array([1.200, 0.250, 0.4390], dtype=np.float64),
            RU_BACK=np.array([3.8, 0.250, 0.4390], dtype=np.float64),
            EXTRINSIC=np.array(
            [[ 0.99883542 ,0.00000000 ,-0.04824738 ,0.00000000],
             [ 0.00046513 ,0.99995353 ,0.00962937 ,0.00000000],
             [ 0.04824513 ,-0.00964060 ,0.99878900 ,0.00000000],
             [ 0.00000000 ,0.00000000 ,0.00000000 ,1.00000000]],
                dtype=np.float32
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
