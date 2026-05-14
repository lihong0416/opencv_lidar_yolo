import numpy as np
from scipy.spatial.transform import Rotation
import open3d as o3d
import cv2
from sklearn.cluster import DBSCAN
import copy

import time



def preprocess_point_cloud(pcd,
                           voxel_size,
                           radius_normal = 0.3,
                           radius_feature = 0.3
                           ):
    """
    对点云进行预处理，包括下采样、法向量估计及FPFH特征计算。
    
    Parameters:
        pcd (o3d.geometry.PointCloud): 输入的点云数据。
        voxel_size (float): 下采样体素的大小，用于控制采样率和邻域半径。
    
    Returns:
        tuple: 下采样后的点云和对应的FPFH特征。
    """
    # Voxel downsampling
    pcd_down = pcd.voxel_down_sample(voxel_size)
    
    # Estimate normals. Note: A larger search radius can improve normal estimation accuracy.
    pcd_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    
    # Compute FPFH features
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
    
    return pcd_down, pcd_fpfh

def register_fpfh(source,
                  target,
                  voxel_size = 0.01,
                  distance_thrd = 0.5,
                  ransac_point_num = 4,
                  itr = 100000,
                  confidence = 0.9999999):
    """
    使用FPFH特征进行粗配准，返回估计的变换矩阵。
    
    Parameters:
        source (o3d.geometry.PointCloud): 源点云。
        target (o3d.geometry.PointCloud): 目标点云。
        voxel_size (float): 用于下采样和特征计算的体素大小。
        
    Returns:
        numpy.ndarray: 4x4 变换矩阵 (Transformation matrix) from source to target.
    """
    # 对源点云和目标点云分别进行预处理
    src_down, src_fpfh = preprocess_point_cloud(source, voxel_size)
    tgt_down, tgt_fpfh = preprocess_point_cloud(target, voxel_size)
    
    
    # 执行基于FPFH特征的RANSAC配准
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_down, tgt_down,
        src_fpfh, tgt_fpfh,
        False,# 是否只使用双向对齐的点
        distance_thrd,  # max_correspondence_distance: limit for matching correspondences
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=ransac_point_num,  # 使用4个随机点对进行RANSAC估计
        checkers=[
            # o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            # o3d.pipelines.registration.CorrespondenceCheckerBasedOnNormal(0.3),  # 弧度（约17°）
            # o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(1.0)
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(itr, confidence)
    )
    
    return result


def detect_plane(pcd, num_thread = 1000):
    '''
    平面检测
    '''
    planes = []  # 存储检测到的平面
    plane_models = []    # 存储对应的平面方程 (a, b, c, d)，平面方程为 ax + by + cz + d = 0
    remaining_points = pcd  # 初始剩余点云

    while True:
        # 检查剩余点云是否还有足够点进行 RANSAC
        if len(remaining_points.points) < num_thread:
            break
        
        # 使用 RANSAC 检测一个平面
        plane_model, inliers = remaining_points.segment_plane(
            distance_threshold=0.05,  # 距离阈值（根据点云密度调整）
            ransac_n=3,             # 拟合平面所需的最小点数（3个点）
            num_iterations=1000     # RANSAC 迭代次数
        )
        
        if len(inliers) == 0:  # 如果没有检测到平面，退出循环
            break
        
        # 提取当前平面点云
        plane_pcd = remaining_points.select_by_index(inliers)
        
        # 检查平面点数是否足够,方向是否满足要求
        if len(plane_pcd.points) >= num_thread and abs(plane_model[2]) > 0.8:
            # 存储有效平面
            planes.append(plane_pcd)
            plane_models.append(plane_model)
        else:
            # 点数不足200，视为噪声（直接丢弃，不加入remaining_points）
            pass  # 不更新remaining_points，这些点已被移除
        
        # 移除已检测平面的点（无论是否有效），继续检测下一个平面
        remaining_points = remaining_points.select_by_index(inliers, invert=True)

    return planes, plane_models

def cluster_point_cloud(points, eps=0.05, min_samples=10, use_only_y=False):
    """
    对点云进行DBSCAN聚类，可选择仅基于y坐标聚类
    
    参数:
        points (np.ndarray): Nx3的点云数据
        eps (float): DBSCAN的邻域半径
        min_samples (int): DBSCAN的最小邻域点数
        use_only_y (bool): 如果True，仅基于y坐标聚类
    
    返回:
        list: 聚类结果列表，每个元素是一个簇的点云(Nx3的np数组)
    """
    # 检查输入是否有效
    if points.shape[0] == 0:
        print("警告: 输入点云为空!")
        return []
    
    if points.shape[1] != 3:
        raise ValueError("输入点云必须是Nx3的数组!")
    
    # 如果仅基于y坐标聚类，则只使用y值
    if use_only_y:
        clustering_data = points[:, 1].reshape(-1, 1)  # 提取y坐标并转为(N,1)
    else:
        clustering_data = points  # 使用完整3D坐标
    
    # DBSCAN聚类
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(clustering_data)
    labels = db.labels_  # 每个点的簇标签(-1表示噪声)
    
    # 统计聚类数量(忽略噪声)
    unique_labels = set(labels)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    
    # 提取每个簇的点
    clusters = []
    for label in unique_labels:
        if label == -1:
            continue  # 跳过噪声点
        
        # 获取当前簇的点索引
        cluster_indices = np.where(labels == label)[0]
        
        # 提取簇点云（仍然是Nx3的完整坐标）
        cluster_points = points[cluster_indices]
        clusters.append(cluster_points)
        
    return clusters


def calculate_segment_centers(segment_length, segment_center, tolerance=0.05):
    """
    计算一维线段的分割中心点（判断是否是2.44的近似倍数）
    
    参数:
        segment_length (float): 线段总长度
        segment_center (float): 线段中心点坐标（一维）
        tolerance (float): 允许的误差范围（默认0.05）
    
    返回:
        list: 分割后的子线段中心点列表（如果符合条件），否则返回空列表
    """
    # 计算理论上的分段数（四舍五入取整）
    n_segments = round(segment_length / 2.44)
    if n_segments < 1:
        return []
    
    # 计算实际的分段长度
    actual_segment_length = segment_length / n_segments
    
    # 判断是否符合近似倍数条件
    if abs(actual_segment_length - 2.44) <= tolerance:
        # print(f"线段长度 {segment_length:.4f} 是2.44的近似倍数（分为 {n_segments} 段）")
        
        # 计算分割后的子线段中心点
        centers = []
        half_length = segment_length / 2  # 线段总半长
        segment_half_length = actual_segment_length / 2  # 每段半长
        
        # 遍历每一段，计算中心点
        for i in range(n_segments):
            # 当前段的起始位置（相对于线段中心）
            start = -half_length + i * actual_segment_length
            # 当前段的中心点位置
            center = segment_center + start + segment_half_length
            centers.append(center)
        
        return centers
    else:
        # print(f"线段长度 {segment_length:.4f} 不是2.44的近似倍数（实际分段长度: {actual_segment_length:.4f}）")
        return []


def correct_point_cloud_orientation(pcd):
    """
    矫正点云姿态使其主要平面（地面）水平
    :param pcd: 输入的点云数据
    :return: 矫正后的点云
    """
    # 1. 计算法向量，要根据点云密度调整
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=0.5, max_nn=30))
    
    # 2. 获取法向量数组
    normals = np.asarray(pcd.normals)
    
    # 3. 筛选大致朝上的法向量（假设地面法向量大致朝上）
    # 法向量在z轴的分量大于0.8（与垂直方向夹角小于37度）
    up_normals = normals[np.abs(normals[:, 2]) > 0.95]
    
    if len(up_normals) == 0:
        print("警告：没有检测到足够多的朝上法向量，不做调整")
        return pcd
    
    # 4. 计算平均法向量（地面法向量）
    avg_normal = np.mean(up_normals, axis=0)
    avg_normal /= np.linalg.norm(avg_normal)  # 归一化
    
    # 5. 计算当前法向量与理想法向量[0,0,1]之间的旋转
    # 计算旋转轴和角度
    target_normal = np.array([0, 0, 1])
    rotation_axis = np.cross(avg_normal, target_normal)
    rotation_axis /= np.linalg.norm(rotation_axis)
    cos_theta = np.dot(avg_normal, target_normal)
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    
    # 6. 创建旋转矩阵
    rotation = Rotation.from_rotvec(theta * rotation_axis)
    rotation_matrix = rotation.as_matrix()
    
    # 7. 应用旋转矫正点云
    corrected_pcd = pcd.rotate(rotation_matrix, center=(0, 0, 0))
    
    # 更新法向量（可选）
    corrected_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=0.5, max_nn=30))
    
    return corrected_pcd






def get_frame_cal(pcd_):
    '''
    先对点云进行ROI裁剪和水平校准，然后找出符合要求的集装箱顶面，给出每个顶面的小车位置、大车位置、高度
    '''
    res = []
    pcd = copy.deepcopy(pcd_)
    
    # 获取ROI
    # pcd = crop_by_bound(pcd, min_bound = [-3, 0.2, 10], max_bound = [3, 15.6+6, 25])
    
    pcd = crop_by_bound(pcd, min_bound = [-3, -2, 10], max_bound = [3, 15.6+4.5, 25])
    o3d.io.write_point_cloud(f"/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/test_data/test.pcd", pcd)

    # 检测平面
    pcds, model = detect_plane(pcd, num_thread=2000)
    print('平面数量',len(pcds))
    for plane_pad in pcds:        
        points_np = np.asarray(plane_pad.points)
        # 聚类
        clusters = cluster_point_cloud(points=points_np, eps=0.1, min_samples=30, use_only_y=True)
        print('聚类结果', len(clusters))
        
        for points in clusters:
            # 创建Open3D点云对象
            # xxx = o3d.geometry.PointCloud()
            # xxx.points = o3d.utility.Vector3dVector(points)
            # o3d.io.write_point_cloud(f'/home/dnt/ws_ros2_rtg/src/algl_stack_scan_package/algl_stack_scan_package/test_data/{int(time.time()*10000)}.pcd', xxx)
            
            # 通过点云数量再次筛选
            if(points.shape[0] < 2000):
                continue

            pcd2d = points[:, :2]

            height = 25.85 - points[:, 2].mean()

            hull = cv2.convexHull(pcd2d.astype(np.float32))

            # 计算最小外接矩形
            rect = cv2.minAreaRect(hull)
            # rect[0]: 矩形中心点坐标 (x,y)
            # rect[1]: 矩形宽度和高度 (width, height)
            # rect[2]: 旋转角度（度，范围[-90,0]）
            
            # 计算中心点
            big_center_trolley = rect[0][1]  # 小车方向，大平面的中心点
            center_gantry = rect[0][0]  # 大车方向，大平面的中心点
            
            # 计算小平面小车方向的位置
            length, width = rect[1]
            if abs(rect[2]) > 80:
                width, length = rect[1]
            print('info:', height, length, width, big_center_trolley, center_gantry)
            center_trolleys = calculate_segment_centers(width, big_center_trolley, tolerance=1)
            for center_trolley in center_trolleys:
                center_trolley = center_trolley  # 将小车位置加上小车偏移量
                
                res.append((center_trolley, center_gantry, height))
                

    return res





def crop_by_bound(pcd, min_bound = None, max_bound = None):
    '''
    fadfa
    '''
    if min_bound is None or max_bound is None:
        # 定义裁剪的包围盒 (Axis-Aligned Bounding Box)
        min_bound = [-100, -100, -100]
        max_bound = [100, 100, 100]
    
    box = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)

    # 对点云进行裁剪 (Crop the point cloud)
    cropped_pcd = pcd.crop(box)
    
    return cropped_pcd


def extract_points_by_normal_z(pcd, threshold=0.9):
    """
    提取法向量Z分量大于阈值的点
    :param pcd: 已经计算好法向量的点云（Open3D点云对象）
    :param threshold: 法向量Z分量的阈值（默认0.9）
    :return: 满足条件的点云（Open3D点云对象）
    """
    # 检查点云是否有法向量
    if not pcd.has_normals():
        raise ValueError("输入点云没有计算法向量！")

    # 获取点云的点坐标和法向量
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    # 筛选法向量Z分量大于阈值的点
    mask = normals[:, 2] > threshold
    filtered_points = points[mask]
    
    # 创建新的点云对象
    filtered_pcd = o3d.geometry.PointCloud()
    filtered_pcd.points = o3d.utility.Vector3dVector(filtered_points)
    
    
    return filtered_pcd


