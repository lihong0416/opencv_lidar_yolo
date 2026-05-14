import numpy as np
import open3d as o3d
from typing import List, Optional
from collections import deque


def merge_pointcloud(cloudpoints: List[o3d.geometry.PointCloud]) -> Optional[o3d.geometry.PointCloud]:
    """
    合并多个点云为一个点云

    Args:
        cloudpoints (List[o3d.geometry.PointCloud]): 需要合并的点云列表

    Returns:
        Optional[o3d.geometry.PointCloud]:
            - 如果输入列表为空，返回 None
            - 如果只有一个点云，返回该点云
            - 如果有多个点云，返回合并后的点云

    Example:
        >>> pcd1 = o3d.geometry.PointCloud()
        >>> pcd2 = o3d.geometry.PointCloud()
        >>> merged = merge_pointcloud([pcd1, pcd2])
        >>> print(type(merged))
        <class 'open3d.cpu.pybind.geometry.PointCloud'>
    """

    if not cloudpoints:  # 更 Pythonic 的空列表检查
        return None
    if len(cloudpoints) == 1:
        return cloudpoints[0]
    
    all_points = []
    for pcd in cloudpoints:
        if pcd.has_points():  # 使用 Open3D 内置方法更清晰
            all_points.append(np.asarray(pcd.points))
    
    if not all_points:  # 没有有效点云
        return None
    
    merged = np.vstack(all_points)
    result = o3d.geometry.PointCloud()
    result.points = o3d.utility.Vector3dVector(merged)
    return result


def max_z_in_y_range_fast(lower_pcd, minY, maxY):
    pts = np.asarray(lower_pcd.points)

    max_z = -999

    for x, y, z in pts:
        if minY <= y <= maxY:
            if 2.0 > z > max_z:
                max_z = z

    return max_z


def move_obb_secondary(obb, offset):
    obb_new = o3d.geometry.OrientedBoundingBox(
        obb.center.copy(),
        obb.R.copy(),
        obb.extent.copy()
    )

    secondary_dir = obb_new.R[:, 1]  # 次方向
    obb_new.center = obb_new.center + secondary_dir * offset

    return obb_new


def draw_normals(pcd, colors=[0, 1, 0]):
    # 法线长度
    normal_length = 0.05

    # 获取点云坐标和法线
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    # 构建 LineSet 显示法线
    line_points = []
    line_indices = []

    for i, (p, n) in enumerate(zip(points, normals)):
        start = p
        end = p + n * normal_length
        line_points.append(start)
        line_points.append(end)
        line_indices.append([2 * i, 2 * i + 1])

    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(line_points),
        lines=o3d.utility.Vector2iVector(line_indices)
    )
    line_set.colors = o3d.utility.Vector3dVector([colors for _ in range(len(line_indices))])  # 绿色
    return line_set


def rays_intersection_2d_simple(p1, n1, p2, n2, tol=1e-6):
    """
    计算两条二维射线是否相交

    参数:
        p1, n1: 第一条射线的起点和方向 (x, y)
        p2, n2: 第二条射线的起点和方向 (x, y)
        tol: 数值容差

    返回:
        (intersect, point, t1, t2)
    """
    # 转换为numpy数组
    p1 = np.array(p1, dtype=float)
    n1 = np.array(n1, dtype=float)
    p2 = np.array(p2, dtype=float)
    n2 = np.array(n2, dtype=float)

    # 计算行列式
    det = n1[0] * n2[1] - n1[1] * n2[0]

    # 如果行列式为0，射线平行
    if abs(det) < tol:
        return False, None, None, None

    # 计算从p1到p2的向量
    r = p2 - p1

    # 求解参数t1和t2
    t1 = (r[0] * n2[1] - r[1] * n2[0]) / det
    t2 = (r[0] * n1[1] - r[1] * n1[0]) / det

    # 计算交点
    point = p1 + t1 * n1

    return True, point, t1, t2


def obb_intersect(obb1: o3d.geometry.OrientedBoundingBox,
                  obb2: o3d.geometry.OrientedBoundingBox) -> bool:
    """
    判断两个 Open3D OBB 是否相交

    原理：
    1. 先用 AABB 快速排除
    2. 使用 Separating Axis Theorem (SAT) 进行精确判断
    """
    # 快速排除（轴对齐包围盒）
    # aabb1 = obb1.get_axis_aligned_bounding_box()
    # aabb2 = obb2.get_axis_aligned_bounding_box()
    # if not aabb1.intersect(aabb2):
    #     return False  # AABB 不相交，OBB 一定不相交

    # 精确 SAT 判断
    # 获取两个 OBB 八个角点
    pts1 = np.asarray(obb1.get_box_points())
    pts2 = np.asarray(obb2.get_box_points())

    # 获取 OBB 的局部坐标系（方向向量）
    R1 = obb1.R
    R2 = obb2.R
    axes = np.column_stack((R1[:, 0], R1[:, 1], R1[:, 2],
                            R2[:, 0], R2[:, 1], R2[:, 2]))  # 6 个主要轴
    # SAT 还可以加上 9 个 cross-product 轴，更精确，但多数情况下6轴就够
    for axis in axes.T:
        axis = axis / np.linalg.norm(axis)
        # 投影两组点到该轴
        proj1 = pts1 @ axis
        proj2 = pts2 @ axis
        # 检查投影是否重叠
        if proj1.max() < proj2.min() or proj2.max() < proj1.min():
            return False  # 找到分离轴
    return True  # 没找到分离轴，OBB 相交


def create_obb_from_obb(obb, offset=[0, 1.5, 0], new_width=0.5, new_height=5.0):
    # 提取原 OBB 信息
    center = np.asarray(obb.center)
    R = np.asarray(obb.R)  # 旋转矩阵
    extent = np.asarray(obb.extent)  # 原 OBB 尺寸 [length, width, height]

    # 主方向（在 XY 平面）
    main_dir = R[:, 0].copy()
    main_dir[2] = 0
    main_dir /= np.linalg.norm(main_dir)

    # 次方向（水平 XY 平面正交）
    perp_dir = np.cross([0, 0, 1], main_dir)
    perp_dir /= np.linalg.norm(perp_dir)

    # 高度方向固定
    height_dir = np.array([0, 0, 1])

    # 新中心沿次方向偏移
    new_center = center + main_dir * offset[0] + perp_dir * offset[1] + height_dir * offset[2]

    # 新 OBB 尺寸
    new_extent = np.array([extent[0], new_width, new_height])  # 长度、高度不变，宽度改为0.5

    # 构建旋转矩阵
    R_new = np.column_stack((main_dir, perp_dir, height_dir))

    # 创建新 OBB
    return o3d.geometry.OrientedBoundingBox(new_center, R_new, new_extent)


def normalize(v):
    return v / np.linalg.norm(v)


def fit_box_plane_pca(pcd):
    pts = np.asarray(pcd.points)

    centroid = np.mean(pts, axis=0)

    pts_centered = pts - centroid

    cov = pts_centered.T @ pts_centered / pts_centered.shape[0]

    eigvals, eigvecs = np.linalg.eigh(cov)

    normal = normalize(eigvecs[:, 0])

    # ==========================
    # 统一方向：指向 +X
    # ==========================

    if normal[0] < 0:
        normal = -normal

    return normal


def get_obb_from_direction(pcd, direction):
    """
    根据 yaw 方向向量生成 OBB（纯 numpy 计算）
    """

    # 取点云 numpy
    points = np.asarray(pcd.points)

    # 归一化 XY 方向
    dir_xy = direction[:2]
    dir_xy = dir_xy / np.linalg.norm(dir_xy)

    # 计算 yaw
    yaw = np.arctan2(dir_xy[1], dir_xy[0])

    # 构造旋转矩阵（绕 Z）
    cos_y = np.cos(yaw)
    sin_y = np.sin(yaw)

    R = np.array([
        [cos_y, -sin_y, 0],
        [sin_y, cos_y, 0],
        [0, 0, 1]
    ])

    # 旋转到对齐坐标系（等价 R.T）
    rotated = points @ R

    # 计算 AABB
    min_bound = rotated.min(axis=0)
    max_bound = rotated.max(axis=0)

    center_rot = (min_bound + max_bound) / 2
    extent = max_bound - min_bound

    # 变回原坐标系
    center = center_rot @ R.T

    # 构造 OBB
    obb = o3d.geometry.OrientedBoundingBox(
        center=center,
        R=R,
        extent=extent
    )

    return obb


def find_longest_plane(pcd, dist_thresh=0.01):
    labels = np.array(pcd.cluster_dbscan(eps=0.08, min_points=80))
    unique_labels = set(labels)
    unique_labels.discard(-1)

    planes = []

    # 对每个 cluster 拟合平面
    for label in unique_labels:

        idx = np.where(labels == label)[0]
        if len(idx) < 50:
            continue

        cluster = pcd.select_by_index(idx)

        plane_model, inliers = cluster.segment_plane(
            distance_threshold=0.005,
            ransac_n=4,
            num_iterations=400
        )

        plane_cloud = cluster.select_by_index(inliers)

        normal = np.array(plane_model[:3])
        d = plane_model[3]

        planes.append({
            "cloud": plane_cloud,
            "normal": normal,
            "d": d
        })

    # 按平面位置分组（合并共面片段）
    # groups = []

    # for plane in planes:
    #
    #     assigned = False
    #
    #     for g in groups:
    #
    #         if abs(plane["d"] - g["d"]) < dist_thresh:
    #             g["cloud"] += plane["cloud"]
    #             assigned = True
    #             break
    #
    #     if not assigned:
    #         groups.append({
    #             "cloud": plane["cloud"],
    #             "d": plane["d"]
    #         })

    # 找点数最多的平面
    best_cloud = None
    best_size = 0
    best_span_y = 0
    direction = None

    # for g in group:
    #     points = g["cloud"].points
    #     size = len(points)
    #
    #     if size > best_size:
    #         best_size = size
    #         best_cloud = g["cloud"]
    for g in planes:
        ypoints = np.asarray(g["cloud"].points)[:, 1]

        span_y = ypoints.max() - ypoints.min()
        if span_y > best_span_y:
            best_span_y = span_y
            best_cloud = g["cloud"]

    if best_cloud is not None:
        points = np.asarray(best_cloud.points)

        # 投影到 XY 平面（二维）
        points_xy = points[:, :2]  # shape (N,2)

        # 计算协方差矩阵
        mean = points_xy.mean(axis=0)
        points_centered = points_xy - mean
        cov = np.cov(points_centered.T)

        # PCA → 特征向量
        eigvals, eigvecs = np.linalg.eigh(cov)

        # 主方向
        idx = np.argmax(eigvals)
        direction = eigvecs[:, idx]  # shape (2,)

        # 投影点到主方向得到长度
        # proj = points_centered @ direction
        # length = proj.max() - proj.min()
        #
        # 次方向宽度（垂直方向）
        # perp_direction = eigvecs[:, 1 - idx]
        # proj_width = points_centered @ perp_direction
        # width = proj_width.max() - proj_width.min()

        # print(f"主方向长度: {length}, 宽度: {width}")

    return best_cloud, direction, planes


def find_points_by_normals(pcd, direction, facing_deg=5.0, bidirectional=True):
    """
    过滤点云，只保留法线几乎平行于 Z 轴的点（例如地面、桌面）。

    :param pcd: 输入的 Open3D 点云对象
    :param angle_tolerance_degrees: 允许的最大偏离角度（度数），默认 10 度
    :return: 过滤后的 Open3D 点云对象
    """
    # 1. 检查是否已有法线，如果没有则自动计算
    if not pcd.has_normals():
        print("点云没有法线，正在自动计算法线...")
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.1,
                max_nn=25
            )
            # search_param=o3d.geometry.KDTreeSearchParamKNN(knn=25)
        )
        # 让法线统一朝向 Z 轴正方向，方便后续处理
        pcd.orient_normals_to_align_with_direction(np.array([0., 0., 1.]))

    # 2. 将点和法线转换为 NumPy 数组
    normals = np.asarray(pcd.normals)

    # =========================
    # 2. 归一化方向
    # =========================
    direction = np.asarray(direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)

    # =========================
    # 3. 计算夹角（点积）
    # =========================
    dots = normals @ direction  # (N,)

    if bidirectional:
        dots = np.abs(dots)

    cos_thresh = np.cos(np.deg2rad(facing_deg))

    mask = dots >= cos_thresh

    match_count = np.sum(mask)

    print(f"点云总数: {len(normals)} | 匹配目标点数: {match_count}")

    if pcd.has_colors():
        colors = np.asarray(pcd.colors)
        colors[mask] = [0, 0, 1]
        pcd.colors = o3d.utility.Vector3dVector(colors)

    indices = np.where(mask)[0]

    return pcd, indices


def predict_container_obb(points, direction):
    """
    从单个点云预测有向包围框

    Args:
        points: array, 单个点云数据 [N, 3]
        direction: array, 方向向量 [2] 或 [3]

    Returns:
        o3d.geometry.OrientedBoundingBox: 有向包围框
    """
    # 计算旋转
    dir_xy = direction[:2]
    norm = np.hypot(dir_xy[0], dir_xy[1])
    if norm == 0:
        return None

    cos_y = dir_xy[0] / norm
    sin_y = dir_xy[1] / norm

    # 转换为数组
    arr = np.asarray(points)
    if arr.shape[0] == 0:
        return None

    # 提取坐标
    x = arr[:, 0]
    y = arr[:, 1]
    z = arr[:, 2]

    # 只旋转XY（避免矩阵乘法）
    xr = cos_y * x + sin_y * y
    yr = -sin_y * x + cos_y * y

    # 计算边界
    min_bound = np.array([
        xr.min(),
        yr.min(),
        z.min()
    ])

    max_bound = np.array([
        xr.max(),
        yr.max(),
        z.max()
    ])

    # 计算中心和尺寸
    center_rot = (min_bound + max_bound) * 0.5
    extent = max_bound - min_bound

    # 旋转回世界坐标
    cx = center_rot[0]
    cy = center_rot[1]

    center = np.array([
        cos_y * cx - sin_y * cy,
        sin_y * cx + cos_y * cy,
        center_rot[2]
    ])

    # 构造旋转矩阵
    R = np.array([
        [cos_y, -sin_y, 0],
        [sin_y, cos_y, 0],
        [0, 0, 1]
    ])

    return o3d.geometry.OrientedBoundingBox(
        center=center,
        R=R,
        extent=extent
    )


def fix_container_width_keep_right(obb, new_width=2.44):
    extent = obb.extent.copy()
    center = obb.center.copy()
    R = obb.R

    old_width = extent[1]
    delta = new_width - old_width

    # OBB 局部 Y 轴（左右方向）
    y_axis = R[:, 1]

    # 中心向 +Y 移动 delta/2
    center = center - y_axis * (delta * 0.5)

    extent[1] = new_width

    return o3d.geometry.OrientedBoundingBox(
        center=center,
        R=R,
        extent=extent
    )


def fix_container_width_keep_left(obb, new_width=2.44):
    extent = obb.extent.copy()
    center = obb.center.copy()
    R = obb.R

    old_width = extent[1]
    delta = new_width - old_width

    # OBB 局部 Y 轴（左右方向）
    y_axis = R[:, 1]

    # 中心向 +Y 移动 delta/2
    center = center + y_axis * (delta * 0.5)

    extent[1] = new_width

    return o3d.geometry.OrientedBoundingBox(
        center=center,
        R=R,
        extent=extent
    )

def bottom_from_z_histogram(pcd, z_min=0.3, z_max=4.0, bin_size=0.01, threshold=10):
    """
    用Z轴直方图统计点数，找到底部Z
    pts: Nx3 numpy array
    bin_size: Z轴直方图每个bin的高度
    threshold: 每个bin最少点数判定为有效底部
    """
    pts = np.asarray(pcd.points)
    if pts.shape[0] == 0:
        return None

    z_all = pts[:, 2]

    mask = (z_all >= z_min) & (z_all <= z_max)
    if not np.any(mask):
        return None

    z = z_all[mask]

    # 同时记录原始索引（后面直接用）
    idx_in_range = np.flatnonzero(mask)

    # 1. 构建 Z 直方图
    bins = np.arange(z_min, z_max + bin_size, bin_size)
    hist, edges = np.histogram(z, bins=bins)

    # 2. 找到第一个满足点数 >= threshold 的 bin
    valid_bins = np.where(hist >= threshold)[0]
    if len(valid_bins) == 0:
        return None

    bottom_z = edges[valid_bins[0]]
    top_z = edges[valid_bins[-1] + 1]

    # 3. 筛选高于 bottom_z 的点生成点云
    mask2 = (z >= bottom_z) & (z <= top_z)
    if not np.any(mask2):
        return None

    idx = idx_in_range[mask2]  # 映射回原始索引
    upper_pcd = pcd.select_by_index(idx)

    return upper_pcd


def box_with_truck_direction(pcd, truck_R, bin_size=0.01, min_points=3):

    pts = np.asarray(pcd.points)

    if len(pts) < 10:
        return False, None

    # ==========================
    # 1. 转车体坐标
    # ==========================
    pts_local = pts @ truck_R
    x = pts_local[:, 0]
    y = pts_local[:, 1]
    z = pts_local[:, 2]

    # ==========================
    # 2. X 方向分箱
    # ==========================
    x_bins = np.arange(x.min(), x.max() + bin_size, bin_size)

    idx = np.digitize(x, x_bins)

    valid_x = []

    # ==========================
    # 3. 每个 x bin 至少 3 个点
    # ==========================
    for i in range(len(x_bins)):
        mask = idx == i
        if np.sum(mask) >= min_points:
            valid_x.extend(x[mask])

    if len(valid_x) < 3:
        return False, None

    valid_x = np.array(valid_x)

    # ==========================
    # 4. 用“有效 x”确定边界
    # ==========================
    x_min = np.min(valid_x)
    x_max = np.max(valid_x)

    # y / z 仍然可以直接 min/max（或你自己改）
    y_min, y_max = np.min(y), np.max(y)
    z_min, z_max = np.min(z), np.max(z)

    if (x_max - x_min) < 0.05 or (y_max - y_min) < 0.05:
        return False, None

    # ==============================
    # 3. 4个角点（Z=0）
    # ==============================
    z_min, z_max = np.percentile(z, [2, 98])
    height = z_max - z_min

    center_local = np.array([
        (x_min + x_max) / 2,
        (y_min + y_max) / 2,
        (z_min + z_max) / 2
    ])

    size = np.array([
        x_max - x_min,  # 长
        y_max - y_min,  # 宽
        height  # 高
    ])

    center_world = center_local @ truck_R.T

    obb = o3d.geometry.OrientedBoundingBox(
        center=center_world,
        R=truck_R,
        extent=size
    )

    return True, obb


class PointCloudAccumulator:
    def __init__(self, window_size=10):
        self.window_size = window_size
        # 固定长度队列
        self.frames = deque(maxlen = window_size)

    def clear(self):
        self.frames.clear()

    def isReady(self):
        return len(self.frames) == self.window_size

    def add_frame(self, raw_pcd):
        self.frames.append(raw_pcd)

    def get_accumulated(self):

        all_points = []
        for pcd in self.frames:
            if pcd.has_points():  # 使用 Open3D 内置方法更清晰
                all_points.append(np.asarray(pcd.points))
    
        if not all_points:  # 没有有效点云
            return None

        merged = np.vstack(all_points)
        result = o3d.geometry.PointCloud()
        result.points = o3d.utility.Vector3dVector(merged)
        # result = result.voxel_down_sample(0.01)
        return result
