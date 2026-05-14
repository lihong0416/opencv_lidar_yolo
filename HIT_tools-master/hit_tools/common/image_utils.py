"""
图像处理工具模块
提供畸变校正、分辨率检查等通用图像处理功能
"""
import cv2
import numpy as np
from typing import Optional, Tuple, Dict

from .constants import RESOLUTION_2K_WIDTH, RESOLUTION_2K_HEIGHT, HIGHVIEW_CAMERA_MAPPING


class ImageUndistorter:
    """
    图像畸变校正器
    使用 initUndistortRectifyMap + remap 方式，与 stackland 保持一致
    对于 C22 (相机ID 38) 使用特殊处理方式（getOptimalNewCameraMatrix + 裁剪）
    缓存映射表以提高性能
    """
    
    def __init__(self):
        self._maps: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    
    def undistort(self, image: np.ndarray,
                  camera_matrix: np.ndarray,
                  dist_coeffs: np.ndarray,
                  cache_key: str = None,
                  camera_name: str = None) -> np.ndarray:
        """
        对图像进行畸变校正
        
        Args:
            image: 输入图像
            camera_matrix: 3x3 相机内参矩阵
            dist_coeffs: 畸变系数
            cache_key: 缓存键（用于复用映射表，如相机ID）
            camera_name: 相机名称（如 'C22'），用于识别需要特殊处理的相机
            
        Returns:
            畸变校正后的图像
        """
        if camera_matrix is None or dist_coeffs is None:
            return image
        
        try:
            h, w = image.shape[:2]
            
            # 判断是否为 C22 (相机ID 38)
            is_c22 = False
            if camera_name:
                # 通过相机名判断
                camera_id = HIGHVIEW_CAMERA_MAPPING.get(camera_name, '')
                is_c22 = (camera_name == 'C22' or camera_id == '38')
            elif cache_key:
                # 尝试从缓存键中提取相机ID
                if '38' in cache_key or 'C22' in cache_key:
                    is_c22 = True
            
            # 生成缓存键
            if cache_key is None:
                cache_key = f"{w}x{h}"
            
            # 检查是否有缓存的映射表
            if cache_key not in self._maps:
                # 确保 dist_coeffs 格式正确（与实际项目保持一致）
                # 实际项目中 dist_coeffs 是 1xN 的 2D 数组，需要确保是连续的
                if dist_coeffs is not None:
                    dist_coeffs = np.ascontiguousarray(dist_coeffs, dtype=np.float32)
                    # 确保是 1xN 格式
                    if dist_coeffs.ndim == 1:
                        dist_coeffs = dist_coeffs.reshape(1, -1)
                    elif dist_coeffs.shape[0] != 1:
                        dist_coeffs = dist_coeffs.reshape(1, -1)
                
                if is_c22:
                    # C22 使用特殊处理：getOptimalNewCameraMatrix
                    new_cam_matrix, _ = cv2.getOptimalNewCameraMatrix(
                        camera_matrix, dist_coeffs, (w, h), 
                        alpha=1, centerPrincipalPoint=True
                    )
                    R = np.eye(3, dtype=np.float32)
                    map1, map2 = cv2.initUndistortRectifyMap(
                        camera_matrix, dist_coeffs, R, new_cam_matrix, 
                        (w, h), cv2.CV_16SC2
                    )
                else:
                    # 其他相机使用与实际项目相同的方式：initUndistortRectifyMap
                    # 第3个参数是 None（无旋转），第4个参数使用原相机矩阵，保持图像尺寸一致
                    # 这与 ImageProcess.prepare_maps 中的调用方式完全一致
                    map1, map2 = cv2.initUndistortRectifyMap(
                        camera_matrix, dist_coeffs, None, camera_matrix, 
                        (w, h), cv2.CV_16SC2
                    )
                self._maps[cache_key] = (map1, map2)
            
            map1, map2 = self._maps[cache_key]
            undistorted = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR)
            
            # C22 需要裁剪: [335:1860, 200:3730]
            if is_c22:
                undistorted = undistorted[335:1860, 200:3730]
            
            return np.ascontiguousarray(undistorted)
            
        except Exception as e:
            print(f"畸变校正失败: {e}")
            return image
    
    def clear_cache(self):
        """清除映射表缓存"""
        self._maps.clear()


# 全局畸变校正器实例
_global_undistorter = ImageUndistorter()


def undistort_image(image: np.ndarray, 
                    camera_matrix: np.ndarray, 
                    dist_coeffs: np.ndarray,
                    cache_key: str = None,
                    camera_name: str = None) -> Optional[np.ndarray]:
    """
    对图像进行畸变校正（使用与 stackland 相同的方式）
    对于 C22 (相机ID 38) 使用特殊处理方式（getOptimalNewCameraMatrix + 裁剪）
    
    Args:
        image: 输入图像
        camera_matrix: 3x3 相机内参矩阵
        dist_coeffs: 畸变系数
        cache_key: 缓存键（用于复用映射表，如相机ID）
        camera_name: 相机名称（如 'C22'），用于识别需要特殊处理的相机
        
    Returns:
        畸变校正后的图像，失败返回原图
    """
    return _global_undistorter.undistort(image, camera_matrix, dist_coeffs, cache_key, camera_name)


def check_resolution_2k(image: np.ndarray) -> Tuple[bool, int, int]:
    """
    检查图像是否为2K分辨率
    
    Args:
        image: 输入图像
        
    Returns:
        (是否为2K, 宽度, 高度)
    """
    h, w = image.shape[:2]
    is_2k = (w == RESOLUTION_2K_WIDTH and h == RESOLUTION_2K_HEIGHT)
    return is_2k, w, h


def check_resolution(image: np.ndarray, 
                     expected_width: int, 
                     expected_height: int) -> Tuple[bool, int, int]:
    """
    检查图像是否为指定分辨率
    
    Args:
        image: 输入图像
        expected_width: 期望宽度
        expected_height: 期望高度
        
    Returns:
        (是否匹配, 实际宽度, 实际高度)
    """
    h, w = image.shape[:2]
    is_match = (w == expected_width and h == expected_height)
    return is_match, w, h


def load_image_safe(file_path: str) -> Tuple[Optional[np.ndarray], str]:
    """
    安全加载图像文件
    
    Args:
        file_path: 图像文件路径
        
    Returns:
        (图像数组或None, 错误信息)
    """
    import os
    
    if not os.path.exists(file_path):
        return None, f"文件不存在: {file_path}"
    
    try:
        # 使用 np.fromfile + cv2.imdecode 的方式加载，兼容 Windows 下的中文路径/文件名
        # 参考: OpenCV 官方常见问题，cv2.imread 在部分环境下不支持非 ASCII 路径
        data = np.fromfile(file_path, dtype=np.uint8)
        if data.size == 0:
            return None, f"无法读取图像数据: {file_path}"
        
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if image is None:
            return None, f"无法解码图像: {file_path}"
        
        return image, ""
        
    except Exception as e:
        return None, f"加载图像失败: {e}"


def resize_image_keep_aspect(image: np.ndarray, 
                             max_width: int = None, 
                             max_height: int = None) -> np.ndarray:
    """
    保持宽高比缩放图像
    
    Args:
        image: 输入图像
        max_width: 最大宽度
        max_height: 最大高度
        
    Returns:
        缩放后的图像
    """
    h, w = image.shape[:2]
    
    scale = 1.0
    if max_width and w > max_width:
        scale = min(scale, max_width / w)
    if max_height and h > max_height:
        scale = min(scale, max_height / h)
    
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    return image


def convert_color_space(image: np.ndarray, 
                        from_space: str = 'BGR', 
                        to_space: str = 'RGB') -> np.ndarray:
    """
    转换颜色空间
    
    Args:
        image: 输入图像
        from_space: 源颜色空间 ('BGR', 'RGB', 'GRAY', etc.)
        to_space: 目标颜色空间
        
    Returns:
        转换后的图像
    """
    conversion_map = {
        ('BGR', 'RGB'): cv2.COLOR_BGR2RGB,
        ('RGB', 'BGR'): cv2.COLOR_RGB2BGR,
        ('BGR', 'GRAY'): cv2.COLOR_BGR2GRAY,
        ('RGB', 'GRAY'): cv2.COLOR_RGB2GRAY,
        ('GRAY', 'BGR'): cv2.COLOR_GRAY2BGR,
        ('GRAY', 'RGB'): cv2.COLOR_GRAY2RGB,
    }
    
    key = (from_space.upper(), to_space.upper())
    if key in conversion_map:
        return cv2.cvtColor(image, conversion_map[key])
    
    return image


def draw_vertical_line(image: np.ndarray, 
                       x: int, 
                       color: Tuple[int, int, int] = (0, 255, 255),
                       thickness: int = 2) -> np.ndarray:
    """
    在图像上绘制竖线
    
    Args:
        image: 输入图像
        x: x坐标
        color: 颜色 (BGR)
        thickness: 线宽
        
    Returns:
        绘制后的图像
    """
    h = image.shape[0]
    result = image.copy()
    cv2.line(result, (x, 0), (x, h), color, thickness)
    return result


def draw_horizontal_line(image: np.ndarray, 
                         y: int, 
                         color: Tuple[int, int, int] = (0, 0, 255),
                         thickness: int = 2) -> np.ndarray:
    """
    在图像上绘制横线
    
    Args:
        image: 输入图像
        y: y坐标
        color: 颜色 (BGR)
        thickness: 线宽
        
    Returns:
        绘制后的图像
    """
    w = image.shape[1]
    result = image.copy()
    cv2.line(result, (0, y), (w, y), color, thickness)
    return result


def draw_point(image: np.ndarray,
               x: int, y: int,
               color: Tuple[int, int, int] = (0, 255, 0),
               radius: int = 5,
               thickness: int = -1) -> np.ndarray:
    """
    在图像上绘制点
    
    Args:
        image: 输入图像
        x, y: 点坐标
        color: 颜色 (BGR)
        radius: 半径
        thickness: 线宽 (-1为填充)
        
    Returns:
        绘制后的图像
    """
    result = image.copy()
    cv2.circle(result, (x, y), radius, color, thickness)
    return result
