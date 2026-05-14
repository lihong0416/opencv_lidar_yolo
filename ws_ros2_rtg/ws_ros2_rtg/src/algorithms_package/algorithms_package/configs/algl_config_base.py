from dataclasses import dataclass, field
from json import load
from typing import Any, Optional

from numpy import dtype, ndarray
import numpy as np


@dataclass
class AlglConfigBase:
    LOG_SAVE_DIR: str
    LOG_SINK: str
    DEBUG: bool = True
    LOG_FORMAT: str = "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level:<8}</level> | {function}:{line} - <cyan>{message}</cyan>"
    LOG_ROTATION: str = "00:00"
    LOG_RETENTION: str = "30 days"
    LOG_LEVEL: str = "INFO"  


@dataclass
class AlglGantryCollisionDetectConfig(AlglConfigBase):
    DIS_K: dict[str, list[float]] = None
    """视觉距离拟合"""
    DIS_TRUCK_K: dict[str, list[float]] = None
    """大车视觉距离拟合"""
    DEVICE_2_AREA: dict[str, int] = None
    """相机对应区域ID"""
    DETECT_AREA: dict[str, list[int]] = None
    """视觉检测区域ROI"""
    DETECT_TRUCK_AREA: dict[str, list[int]] = None
    """视觉分割检测区域ROI，基于矫正后的视觉，大车方向的集卡分割模型特殊处理"""
    TRANSFORM_MATRICES: dict[int, tuple[ndarray[Any, dtype[Any]], float, float]] = None
    #检测模型裁剪区域
    DET_CROP_DICT:dict[int, list[int]] = None
    SEG_CROP_DICT:dict[int, list[int]] = None
    """点云变换矩阵"""
    SIDE_DEVICE_2_AREA: dict[str, int] = None
    """侧面相机对应区域ID"""
    SIDE_DETECT_TRUCK_AREA: dict[str, list[int]] = None
    """侧面视觉检测区域ROI，基于矫正后的视觉"""

    # 激光雷达处理参数
    LIDAR_X_MAX: float = 25.0
    """激光雷达X轴最大值"""
    LIDAR_X_MIN: float = 0.2
    """激光雷达X轴最小值"""
    LIDAR_Z_MIN: float = 0.1
    """激光雷达Z轴最小值"""
    LIDAR_X_THRESHOLD: float = 3.0
    """激光雷达X轴阈值"""
    LIDAR_Z_THRESHOLD: float = 0.2
    """激光雷达Z轴阈值"""
    LIDAR_SPLIT_X: float = 0.6
    """激光雷达左右区域分割点"""
    LIDAR_LEFT_NB_POINTS: int = 10
    """激光雷达左侧区域邻居点数"""
    LIDAR_LEFT_RADIUS: float = 0.05
    """激光雷达左侧区域半径"""
    LIDAR_RIGHT_NB_POINTS: int = 5
    """激光雷达右侧区域邻居点数"""
    LIDAR_RIGHT_RADIUS: float = 0.1
    """激光雷达右侧区域半径"""

    # LiDAR 有效目标过滤参数
    LIDAR_OBJECT_VOXEL_SIZE: float = 0.06
    """有效目标聚类体素大小，单位米"""

    LIDAR_OBJECT_MIN_POINTS: int = 30
    """一个有效目标簇至少需要的点数"""

    LIDAR_OBJECT_MIN_VOXELS: int = 8
    """一个有效目标簇至少需要的体素数量"""

    LIDAR_OBJECT_MIN_Y_SPAN: float = 0.15
    """有效目标在 Y 方向的最小宽度，单位米"""

    LIDAR_OBJECT_MIN_Z_SPAN: float = 0.10
    """有效目标在 Z 方向的最小高度，单位米"""

    LIDAR_OBJECT_MAX_LINE_RATIO: float = 50.0
    """细长线状点云过滤阈值，数值越小过滤越严格"""

    LIDAR_X_MIN_VALID_POINTS: int = 20
    """计算 x_min 前至少需要的有效点数量"""

    LIDAR_CLUSTER_MAX_VOXELS_FOR_BFS: int = 12000
    """体素聚类时允许的最大体素数量，防止 BFS 过慢"""


    # LiDAR 有效目标过滤参数
    #LIDAR_OBJECT_VOXEL_SIZE: float = 0.06
    """有效目标聚类体素大小，单位米"""

    #LIDAR_OBJECT_MIN_POINTS: int = 30
    """一个有效目标簇至少需要的点数"""

    #LIDAR_OBJECT_MIN_VOXELS: int = 8
    """一个有效目标簇至少需要的体素数量"""

    #LIDAR_OBJECT_MIN_Y_SPAN: float = 0.15
    """有效目标在 Y 方向的最小宽度，单位米"""

    #LIDAR_OBJECT_MIN_Z_SPAN: float = 0.10
    """有效目标在 Z 方向的最小高度，单位米"""

    #LIDAR_OBJECT_MAX_LINE_RATIO: float = 6.0
    """细长线状点云过滤阈值，数值越小过滤越严格"""

    #LIDAR_X_MIN_VALID_POINTS: int = 10
    """计算 x_min 前至少需要的有效点数量"""

    #LIDAR_CLUSTER_MAX_VOXELS_FOR_BFS: int = 12000
    """体素聚类时允许的最大体素数量，防止 BFS 过慢"""


@dataclass
class AlglGantryPositionConfig(AlglConfigBase):
    FORWARD_UNIT: ndarray = None
    """前向的单位向量"""
    CROSS_UNIT: ndarray = None
    """横向的单位向量"""
    ORIGIN_EAST: float = None
    """零点的UTM坐标,目前以第7贝为中心 TODO"""
    ORIGIN_NORTH: float = None
    """零点的UTM坐标,目前以第7贝为中心 TODO"""
    TEST_POSITION_ADD: float = None
    """gantry_position偏差"""
    AGSS_DISTANCE: float = None
    """两个单点激光的距离"""
    MAP_PATH: str = None
    """map_path TODO 相对路径"""
    LAND_SEG_ROI: dict[str, list[int]] = None
    OCR_CONFIG: str = None
    LAND_MODEL_P: str = None
    # 大车视觉定位配置
    HOMOGRAPHY_MATRIX_C22: ndarray = None
    """大车视觉定位单应矩阵"""
    CENTER_X_C22: int = None
    """大车视觉定位图像中心x坐标"""
    OFFSET_C22: float = None
    """大车视觉定位定位偏移量"""
    Y_COOR_LIMIT: list[int] = None
    """Y坐标过滤范围 [min, max]"""
    BAYNUM_LIST_Y1: list[str] = None
    """Y1堆场贝位号白名单"""
    BAYNUM_LIST_Y2: list[str] = None
    """Y2堆场贝位号白名单"""
    RMC_KAPPA1: float = None
    """RMC信息计算参数KAPPA1"""
    RMC_KAPPA2: float = None
    """RMC信息计算参数KAPPA2"""
    RMC_BIAS: float = None
    """RMC信息计算参数BIAS"""
    CAMERA_CROP_ROI: dict[str, dict[str, Any]] = None
    # Bias计算系数配置
    BIAS_COEF_X: float = None
    """Bias计算的X系数"""
    BIAS_COEF_Y: float = None
    """Bias计算的Y系数"""
    BIAS_CONSTANT: float = None
    """Bias计算的常数项"""
    BIAS_OFFSET_COEF: float = 1.9164

    BIAS_COEF_X: float = None
    """视觉定位信息计算参数BIAS_COEF_X"""
    BIAS_COEF_Y: float = None
    """视觉定位计算参数BIAS_COEF_Y"""
    BIAS_CONSTANT: float = None
    """视觉定位计算参数BIAS_CONSTANT"""

@dataclass
class AlglPersonDetectConfig(AlglConfigBase):
    # 相机配置信息
    CAMERA_INFO: Optional[dict[str, dict[str, Any]]] = None

    # 大车区域人员检测配置
    GANTRY_CAMERA_INFO: Optional[dict[str, dict[str, Any]]] = None

    # 大车区域人员平视俯视视角检测配置
    BORDER_EREAS_FILTER: Optional[dict[str, dict[float, Any]]] = None

    #大车区域仰视平视过滤高度
    BORDER_HEIGHT_FILTER: Optional[dict[str, dict[float, Any]]] = None

    #根据吊具高度和预测面积过滤
    LIFT_HEIGHT_AREA: Optional[dict[int, Any]] = None
    LIFT_HEIGHT_AREA_DEVICE_ID: Optional[list[int]] = None

    # 堆场区域人员检测配置
    SPREADER_CAMERA_INFO: Optional[dict[str, dict[str, Any]]] = None

    # 俯视角相机列表（用于入侵检测）
    OVERHEAD_CAMERAS: Optional[list[str]] = None

    # 入侵检测配置
    INVASION_CONFIG: Optional[dict[str, Any]] = None

    # 绘制配置
    DRAW_CONFIG: Optional[dict[str, Any]] = None

    # T653_0919版本特有配置
    HEIGHT_CALCULATION_PARAMS: Optional[dict[str, dict[str, list[float]]]] = None
    DEFAULT_HEIGHT: Optional[float] = None
    MODEL_PATHS: Optional[dict[str, str]] = None

    def get_camera_info(self, camera_id):
        """获取相机信息，优先从SPREADER_CAMERA_INFO获取"""
        if self.SPREADER_CAMERA_INFO and camera_id in self.SPREADER_CAMERA_INFO:
            cameras_info = self.SPREADER_CAMERA_INFO
        elif self.GANTRY_CAMERA_INFO and camera_id in self.GANTRY_CAMERA_INFO:
            cameras_info = self.GANTRY_CAMERA_INFO
        elif self.CAMERA_INFO and camera_id in self.CAMERA_INFO:
            cameras_info = self.CAMERA_INFO
        elif self.BORDER_EREAS_FILTER and camera_id in self.BORDER_EREAS_FILTER:
            cameras_info = self.BORDER_EREAS_FILTER
        elif self.BORDER_HEIGHT_FILTER and camera_id in self.BORDER_HEIGHT_FILTER:
            cameras_info = self.BORDER_HEIGHT_FILTER
        else:
            raise ValueError(f"Camera {camera_id} not found in any camera info configuration")

        area_code = cameras_info[camera_id]["area_code"]
        detect_area = np.array(cameras_info[camera_id]["detect_area"]).reshape(-1, 2)
        return area_code, detect_area


@dataclass
class SideSafetyLiftLidarConfig:
    LL_FRONT: np.ndarray
    LL_BACK: np.ndarray
    RU_FRONT: np.ndarray
    RU_BACK: np.ndarray
    EXTRINSIC: np.ndarray

    BIN_SIZE_M: float
    CONSECUTIVE_BINS: int
    COUNT_THR: int
    MAX_BINS_SCAN: int

    #绘制图像的参数
    HIST_BINS: int
    MAX_DRAW_BINS: int

@dataclass
class AlglSideSafetyConfig(AlglConfigBase):
    CLASS_COLOR: dict[str, tuple[int]] = None
    """类别颜色配置"""
    FYA_DAOBA_CONFIG: dict = None
    """防压导板检测配置"""
    CAMERA_CONFIG: dict = None
    """相机内参配置"""
    TRUCK_CABIN_SMASH_CONFIG: dict = None
    """侧面车头防砸区域配置"""
    TRUCK_CABIN_SMASH_MARGIN: dict[str, dict[int, int]] = None
    """侧面车头防砸集卡后视镜余量"""
    POINTS_IMG_TRANSFORM_MATRICES: dict = None
    """点云与图像配准转换矩阵"""
    LIFT_LIDAR_CONFIG: dict[int, SideSafetyLiftLidarConfig] = None
    """激光雷达吊具检测配置"""
    TRUCK_BED_HEIGHT_CONFIG: dict = None
    """车板高度检测配置"""


@dataclass
class AlglSpreaderPositionConfig(AlglConfigBase): ...


@dataclass
class StackLandLineDetectConfig:
    DISTANCE_THRESHOLD: float
    """偏移距离阈值"""
    OFFSET_CONFIG: dict[str, list[int]]
    """偏移配置，key: 箱角位置, value: [x_offset, y_offset]"""


@dataclass
class StackLandLaserRoiConfig:
    ROI_X: tuple
    ROI_Y: tuple


@dataclass
class StackLandLaserConfig:
    ROI_GROUP: dict[float, StackLandLaserRoiConfig]
    """根据集装箱高度选择不同的ROI"""
    DISTANCE_THRESHOLD: float
    MAX_DIST: float
    MIN_X_SPAN: float
    """用来判断是否遮挡（单位是米）"""
    CONTAINER_HEIGHT_ROI_X: tuple
    CONTAINER_HEIGHT_ROI_Y: tuple
    """用来计算集装箱高度参数"""
    CONTAINER_HEIGHT_THRESHOLD: float
    """用来区分是2.9m箱还是2.6m箱的长度阈值"""
    OCCLUSION_RADIUS: float
    """遮挡检测半径"""
    OCCLUSION_ANGLE_SECTORS: int
    """将360度划分为多少个扇区"""
    OCCLUSION_THRESHOLD: float
    """遮挡阈值，超过此比例认为遮挡"""


@dataclass
class FitterConfig:
    """Fitter配置基类"""
    SPREADER_20_CONFIG: Optional[dict] = None
    SPREADER_40_CONFIG: Optional[dict] = None

@dataclass
class AlglStackLandDetectConfig(AlglConfigBase):
    CAM_2_POS: dict[str, str] = None
    DIR_CONFIG: dict = None
    """方向配置"""
    LINE_DETECT_CONFIG: StackLandLineDetectConfig = None
    """箱角线检测配置""" 
    FITTER_CONFIG: FitterConfig = None
    LASER_GANTRY_CONFIG: StackLandLaserConfig = None
    """2D激光雷达大车方向配置"""
    LASER_TROLLEY_CONFIG: StackLandLaserConfig = None
    """2D激光雷达小车方向配置"""


@dataclass
class StackScanModelDefault:
    image_W: int
    image_H: int
    imgsz: int
    conf: float
    kpt_conf: float
    model: str


@dataclass
class StackScanLidarConfig:
    extrinsics: ndarray


@dataclass
class StackScanCameraConfig:
    cam_height: float
    trolley_offset: float
    gantry_pos: float
    row_match_threshold: float
    gantry_pos: float
    h_side: float
    x_center_world: float
    World_Bias: float
    empty_height: float
    h_side: float
    spread_max: float
    row_position_reference: ndarray
    row_center_offset: float
    lane_width_m: float
    offset_m: float
    half_w_m: float
    min_in: int
    min_flank: int
    K: ndarray
    D: ndarray
    T: ndarray
    lidars: dict[str, StackScanLidarConfig]
    plc_id: str


@dataclass
class StackScanSensorConfig:
    model_defaults: StackScanModelDefault
    cameras: dict[str, StackScanCameraConfig]


@dataclass
class AlglStackScanConfig(AlglConfigBase):
    offset_from_bay_center_threshold: float = 0.5
    sensor_configs: Optional[StackScanSensorConfig] = None


@dataclass
class AlglSpreaderCollisionDetectConfig(AlglConfigBase):
    ROI_RANGE: list[float] = field(default_factory=lambda: [])
    LIDAR_CONFIG: dict[int, Any] = field(default_factory=lambda: {})
    """2D激光雷达配置"""
    MIN_X_SPAN: float = 0
    """用来判断是否遮挡（单位是米）"""
    CONTAINER_HEIGHT_ROI_X: tuple = field(default_factory=lambda: (0, 3))
    CONTAINER_HEIGHT_ROI_Y: tuple = field(default_factory=lambda: (-0.5, 0.5))
    """用来计算集装箱高度参数"""
    CONTAINER_HEIGHT_THRESHOLD: float = field(default_factory=lambda: 3.2)
    """用来区分是2.9m箱还是2.6m箱的长度阈值"""


@dataclass(slots=True)
class AlglTruckDetectConfig(AlglConfigBase):
    CAMERA_ID_TUPLE: tuple[str, ...] = ("19", "20", "38")
    CAMERA_SHAPES: dict[str, tuple[int, int, int]] = field(
        default_factory=lambda: {
            "19": (1440, 2560, 3),
            "20": (1440, 2560, 3),
            # "38": (1525, 3530, 3),
            "38": (2160, 3840, 3)
        }
    )
    ALWAYS_SAVE_DEBUG_IMG: bool = False
    CAR_POLYGON_MARGINS: tuple[int, int, int, int] = (15, 0, 15, 0)
    sort_max_age: int = None
    sort_min_hits: int = None
    sort_iou_thresh: float = None
    CNTR_SIZE: dict[str, dict[str, int]] = None
    DETECT_AREA: dict[str, list[int]] = None
    HAS_TRUCK_AREA: dict[str, list[int]] = None
    CAR_NUM_AREA: dict[str, dict[str, dict[str, list[int]]]] = None
    CLASS_COLOR: dict[str, tuple[int, int, int]] = None
    WORK_AREA: dict[str, dict[str, list[int]]] = None
    CENTER_PARAMS: dict[str, dict[str, int]] = None
    """图像中引导中心"""
    PICK_CENTER_PARAMS: dict[str, dict[str, int]] = None
    """图像中抓箱引导中心，CENTER_PARAMS是车板的引导中心"""
    OFFSET_PARAMS: dict[tuple, tuple[float, float]] = None
    """偏移量"""
    CAR_OCR_CONFIG_C22: dict[str, str] = None
    CAR_OCR_CONFIG_C89: dict[str, str] = None
    CAMERA_GUIDE_EP: dict[str, dict[str, tuple[float, float]]] = None


@dataclass
class AlglTruckOcrConfig(AlglConfigBase):
    DOOR_OCR_CONFIG: dict[str, str] = None
    SIDE_OCR_CONFIG: dict[str, str] = None
    CAR_OCR_CONFIG: dict[str, str] = None


@dataclass
class AlglCameraConfig:
    CAMERA_INTRINSICS: dict[str, dict[str, Any]]


@dataclass
class ControllerConfig:
    """控制器配置基类"""

    AUTO_ALIGNMENT_ROWS: Optional[list] = None

@dataclass
class MainPkgConfig:
    FITTER_CONFIG: FitterConfig
    CONTROL_CONFIG: ControllerConfig
    STANDAR_ROW_POS: list[float]
    ALIGNMENT_ROW_POS: list[float] 
    HOIST_VEL_MAX: float = 1.0
    HOIST_ACC_MAX: float = 0.113
    HOIST_DEC_MAX: float = 0.24
    TROLLEY_VEL_MAX: float = 1.16
    TROLLEY_ACC_MAX: float = 0.3
    TROLLEY_DEC_MAX: float = 0.3
    GANTRY_VEL_MAX: float = 1.5
    GANTRY_ACC_MAX: float = 0.15
    GANTRY_DEC_MAX: float = 0.15
    HOIST_TOP_STOP_HEIGHT: float = 20.86
    SKEW_POS_ZERO: int = 517


@dataclass(slots=True)
class LidarChannel:
    id: int
    name: str
    transform: np.ndarray


@dataclass(slots=True)
class AlglLidarConfig:
    TROLLEY_CONFIG: dict[str, Any]
    TRANSFORM_CONFIG: dict[str, LidarChannel]
