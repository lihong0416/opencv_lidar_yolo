import io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os
import fnmatch
from pathlib import Path
from PIL import Image
import time
import re


def visualize_subset(full_points, subset_points, distance, save_path=None):
    """
    可视化两组点云，其中 subset_points 是 full_points 的子集。
    full_points：n*d numpy数组，背景点
    subset_points：m*d numpy数组，需要高亮显示
    save_path：可选，保存路径
    """
    plt.figure(figsize=(6, 6))
    
    # 只有当full_points不等于subset_points时才分别绘制，否则只绘制一组
    if full_points is not subset_points and not np.array_equal(full_points, subset_points):
        # 绘制背景点
        plt.scatter(full_points[:, 0], full_points[:, 1], c='blue', s=0.5, label='Full points')
        
        # 绘制子集点
        plt.scatter(subset_points[:, 0], subset_points[:, 1], c='red', s=0.5, label='Subset points')
    else:
        # 如果两组点完全相同，只绘制一组
        plt.scatter(full_points[:, 0], full_points[:, 1], c='blue', s=0.5, label='Points')
    
    plt.xlim(2.5, 3.7)
    plt.ylim(-0.3, 0.2) 
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    
    # 在图中添加距离文本
    plt.text(0.02, 0.98, f"Distance: {distance:.4f}m", 
             transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='top', horizontalalignment='left',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        if isinstance(save_path, (str, os.PathLike)):
            print(f"✅ 已保存图像: {save_path}")
            print(f"   计算距离: {distance:.4f} m")
    else:
        plt.show()


def visualize_all_points_with_roi(points, roi_x, roi_y, save_path=None, title="All Points with ROI"):
    """
    可视化所有点云，并将目标区域(ROI)的点用红色高亮显示
    points：n*d numpy数组，所有点云
    roi_x: 目标区域X轴范围 (min_x, max_x)
    roi_y: 目标区域Y轴范围 (min_y, max_y)
    save_path：可选，保存路径
    title：图片标题
    """
    plt.figure(figsize=(6, 6))
    
    # 将点云分为两部分：ROI内和ROI外
    mask_roi = (
        (points[:, 0] > roi_x[0]) & 
        (points[:, 0] <= roi_x[1]) & 
        (points[:, 1] > roi_y[0]) & 
        (points[:, 1] <= roi_y[1])
    )
    
    roi_points = points[mask_roi]
    other_points = points[~mask_roi]
    
    # 绘制非ROI区域点（蓝色）
    plt.scatter(other_points[:, 0], other_points[:, 1], c='blue', s=0.5, label='Other points', alpha=0.5)
    
    # 绘制ROI区域点（红色）
    plt.scatter(roi_points[:, 0], roi_points[:, 1], c='red', s=1.5, label='ROI points')
    
    # 绘制ROI区域边界
    roi_rect = Rectangle(
        (roi_x[0], roi_y[0]), 
        roi_x[1] - roi_x[0], 
        roi_y[1] - roi_y[0],
        linewidth=1.5, edgecolor='green', facecolor='none', linestyle='--', alpha=0.8, label='ROI Boundary'
    )
    plt.gca().add_patch(roi_rect)
    
    # 设置坐标轴范围

    plt.xlim(min(points[:, 0]) - 5, max(points[:, 0]) + 5)
    plt.ylim(min(points[:, 1]) - 5, max(points[:, 1]) + 5)
    
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title(title)
    plt.legend(loc='upper right', fontsize=8)
    plt.grid(True, alpha=0.3)
    
    # 添加统计信息
    stats_text = f"Total points: {len(points)}\n"
    stats_text += f"ROI points: {len(roi_points)}\n"
    stats_text += f"ROI X: [{roi_x[0]:.2f}, {roi_x[1]:.2f}]\n"
    stats_text += f"ROI Y: [{roi_y[0]:.2f}, {roi_y[1]:.2f}]"
    
    plt.text(0.02, 0.98, stats_text, 
             transform=plt.gca().transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='left',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7))
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        if isinstance(save_path, (str, os.PathLike)):
            print(f"✅ 已保存所有点云图像: {save_path}")
            print(f"   ROI区域内点数: {len(roi_points)}/{len(points)}")
    else:
        plt.show()


def visualize_roi_points(points, roi_x, roi_y, distance=None, save_path=None, title="ROI Points"):
    """
    可视化局部 ROI 点云（仅显示 ROI 内的点），可选高亮距离信息。
    points：n*d numpy数组，所有点云
    roi_x: ROI X 范围 (min_x, max_x)
    roi_y: ROI Y 范围 (min_y, max_y)
    distance: 可选，显示检测距离
    save_path：可选，保存路径
    """
    plt.figure(figsize=(6, 6))

    mask_roi = (
        (points[:, 0] > roi_x[0]) &
        (points[:, 0] <= roi_x[1]) &
        (points[:, 1] > roi_y[0]) &
        (points[:, 1] <= roi_y[1])
    )
    roi_points = points[mask_roi]

    if len(roi_points) > 0:
        plt.scatter(roi_points[:, 0], roi_points[:, 1], c='red', s=1.5, label='ROI points')
        x_min, x_max = float(np.min(roi_points[:, 0])), float(np.max(roi_points[:, 0]))
        y_min, y_max = float(np.min(roi_points[:, 1])), float(np.max(roi_points[:, 1]))
        x_pad = max(0.03, (x_max - x_min) * 0.2)
        y_pad = max(0.03, (y_max - y_min) * 0.2)
        plt.xlim(x_min - x_pad, x_max + x_pad)
        plt.ylim(y_min - y_pad, y_max + y_pad)
    else:
        plt.xlim(roi_x[0], roi_x[1])
        plt.ylim(roi_y[0], roi_y[1])
        plt.text(
            0.5, 0.5, "No points in ROI",
            transform=plt.gca().transAxes,
            fontsize=11,
            ha='center',
            va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8),
        )

    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title(title)
    handles, labels = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend(loc='upper right', fontsize=8)
    plt.grid(True, alpha=0.3)

    info = f"ROI points: {len(roi_points)}\nROI X: [{roi_x[0]:.2f}, {roi_x[1]:.2f}]\nROI Y: [{roi_y[0]:.2f}, {roi_y[1]:.2f}]"
    if distance is not None:
        info = f"Distance: {distance:.4f}m\n" + info
    plt.text(
        0.02, 0.98, info,
        transform=plt.gca().transAxes, fontsize=9,
        verticalalignment='top', horizontalalignment='left',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lavender', alpha=0.75),
    )

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        if isinstance(save_path, (str, os.PathLike)):
            print(f"✅ 已保存ROI点云图像: {save_path}")
    else:
        plt.show()


class SinglePositionDetector:
    '''
    每一个单点激光单独配置
    '''
    def __init__(self,
                 type=0,
                 roi_x=(3.33, 5),
                 roi_y=(-0.25, 0.25),
                 max_dist=0.005,
                 min_x_span=0.5,
                 container_height_roi_x=(0, 3),
                 container_height_roi_y=(-0.5, 0.5),
                 container_height_threshold=3.2,
                 need_Mirror=False,
                 need_treatment=False):
        
        self.type = type
        self.roi_x = roi_x
        self.roi_y = roi_y
        self.max_dist = max_dist
        self.min_x_span = min_x_span
        self.container_height_roi_x = container_height_roi_x
        self.container_height_roi_y = container_height_roi_y
        self.container_height_threshold = container_height_threshold
        self.need_Mirror = need_Mirror
        self.need_treatment = need_treatment
      

    def _check_occlusion(self, pts):
        """
        检查点云是否被遮挡
        返回: (is_occluded, reason)
        is_occluded: True表示被遮挡，False表示正常
        reason: 遮挡原因描述
        """
        # 检查x轴方向跨度是否足够
        roi_pts = pts
        if len(roi_pts) > 0:
            x_span = abs(roi_pts[:, 0].max() - roi_pts[:, 0].min())
            if x_span < self.min_x_span:
                return True, f"x轴方向跨度不足({x_span:.3f}m < {self.min_x_span}m)"
        
        return False, "正常"

    def get_container_height(self, pts, save_path=None):
        # 我们不使用大车方向进行箱高计算，如果输入大车方向数据，返回-1表示
        if self.type == 1:
            return -1
        
        # 遮挡检测
        is_occluded, reason = self._check_occlusion(pts)
        
        if is_occluded:
            print(f"⚠️ 点云被遮挡: {reason}")
            filtered_pts = self._filter_points(pts, self.container_height_roi_x, self.container_height_roi_y)
            visualize_subset(pts, filtered_pts, 0, save_path=save_path)
            return -1  # 返回-1表示遮挡
        
        filtered_pts = self._filter_points(pts, self.container_height_roi_x, self.container_height_roi_y)
        if len(filtered_pts) == 0: 
            return 0
        
        height = abs(filtered_pts[:, 0].max() - 0)

        if height > self.container_height_threshold:
            height = 2.9
        elif height > 2:
            height = 2.6
        else:
            height = 0

        if save_path:
            visualize_subset(pts, filtered_pts, height, save_path=save_path)
        return height

    def _filter_points(self, pts, roi_x, roi_y):
        """
        对单帧激光数据进行过滤：
        去除 |x| > x_limit 或 |y| > y_limit 的点。
        返回过滤后的新点云。
        """
        mask = (
            (pts[:, 0] > roi_x[0]) & 
            (pts[:, 0] <= roi_x[1]) & 
            (pts[:, 1] > roi_y[0]) & 
            (pts[:, 1] <= roi_y[1]))
        filtered_pts = pts[mask]
        return filtered_pts
    

    def _transform_pts(self, points):
        '''
        _transform_pts 的 Docstring
        
        :param self: 说明
        :param points: 说明
        '''

        if self.need_Mirror:
            points = points.copy()
            points[:,1] = -points[:,1]
        

        return points

    def _cluster_by_dimension(self, points: np.ndarray, dim: int, max_dist: float):
        """
        根据指定维度聚类点
        :param points: n*d numpy数组
        :param dim: 选择聚类的维度
        :param max_dist: 同一簇内最大允许距离
        :return: list of clusters，每个簇是 numpy 数组，shape = (簇内点数, d)
        """
        if points is None or len(points) == 0:
            return []

        if dim < 0 or dim >= points.shape[1]:
            raise ValueError("dim out of range")

        # 按指定维度排序，保留原始索引
        sorted_idx = np.argsort(points[:, dim])
        sorted_points = points[sorted_idx]

        clusters = []
        cluster_idx = [0]

        for i in range(1, len(sorted_points)):
            if abs(sorted_points[i, dim] - sorted_points[i-1, dim]) <= max_dist:
                cluster_idx.append(i)
            else:
                clusters.append(sorted_points[cluster_idx])
                cluster_idx = [i]

        if cluster_idx:
            clusters.append(sorted_points[cluster_idx])

        return clusters

    def detect(self, pts, save_path=None, save_all_path=None, save_roi_path=None):
        '''
        检测并返回结果
        save_path: 保存路径，只保存一张可视化图片
        '''
        # 第一步：遮挡检测
        is_occluded, reason = self._check_occlusion(pts)
        
        if is_occluded:
            print(f"⚠️ 点云被遮挡: {reason}")
            # 可视化遮挡情况
            filtered_pts = self._filter_points(pts, self.roi_x, self.roi_y)
            if save_path:
                visualize_subset(pts, filtered_pts, 0, save_path=save_path)
            return -1  # 返回-1表示遮挡

        # 第二步：镜像点云
        # pts = self._transform_pts(pts)

                # 第一步：可视化所有点云（包含ROI高亮）
        print(f"    可视化所有点云（包含ROI高亮）...")
        visualize_all_points_with_roi(pts, self.roi_x, self.roi_y, save_path=save_all_path, title=f"All Points with ROI")
        if save_roi_path:
            visualize_roi_points(pts, self.roi_x, self.roi_y, save_path=save_roi_path, title="ROI Points")
        
        filtered_pts = self._filter_points(pts, self.roi_x, self.roi_y)

        if len(filtered_pts) == 0:
            # 更精细的目标区域
            filtered = self._filter_points(pts, (2.5, 3.7), (-0.25, 0.2))
            if save_path:
                visualize_subset(filtered, filtered, 0, save_path=save_path)
            if save_roi_path:
                visualize_roi_points(pts, self.roi_x, self.roi_y, distance=0, save_path=save_roi_path, title="ROI Points")
            return 0
        
        
        # # # 对大车L6方向的特殊处理
        if self.need_treatment:
            clusters = self._cluster_by_dimension(filtered_pts, 0, 0.005)

            # 处理台阶不明显时的斜坡数据
            clusters = [
                cluster for cluster in clusters 
                if cluster is not None and len(cluster) > 15
            ]
            
            # 筛选出y轴长度大于0.01m的聚类
            valid_clusters = [
                cluster for cluster in clusters 
                if cluster is not None and len(cluster) >= 2 and 
                (max(p[1] for p in cluster) - min(p[1] for p in cluster)) > 0.01
            ]
            
            print(f"找到 {len(clusters)} 个聚类，其中 {len(valid_clusters)} 个聚类满足y轴长度大于0.005m的条件")
            print(f"每个聚类的y轴长度分别为: {[max(p[1] for p in cluster) - min(p[1] for p in cluster) for cluster in clusters if cluster is not None and len(cluster) >= 2]}")

            # 选择距离X轴0点最近的聚类
            if valid_clusters:
                # 使用lambda计算距离，选择距离最小的聚类
                selected_cluster = min(
                    valid_clusters,
                    key=lambda c: abs(sum(p[0] for p in c) / len(c))
                )
                y_max = max(p[1] for p in selected_cluster)
                filtered_pts = self._filter_points(pts, self.roi_x, (y_max, self.roi_y[1]))
                clusters = self._cluster_by_dimension(filtered_pts, 0, self.max_dist)
        else:
            clusters = self._cluster_by_dimension(filtered_pts, 0, self.max_dist)
        clusters = self._cluster_by_dimension(filtered_pts, 0, self.max_dist)
        if len(clusters) == 0:
            distance = 0
            filtered = self._filter_points(pts, (2.5, 3.7), (-0.25, 0.5))
            visualize_subset(filtered, filtered_pts, distance, save_path=save_path)
            if save_roi_path:
                visualize_roi_points(pts, self.roi_x, self.roi_y, distance=distance, save_path=save_roi_path, title="ROI Points")
            return distance
        
        # 按簇大小排序（降序）
        clusters_sorted = sorted(clusters, key=len, reverse=True)
        if len(clusters_sorted) >= 3 and self.type == 1:
            print(f"检测到 {len(clusters_sorted)} 个簇，最大簇大小：{len(clusters_sorted[0])} 点，第二大簇大小：{len(clusters_sorted[1])} 点，第三大簇大小：{len(clusters_sorted[2])} 点")     
            final_cluster = clusters_sorted[0]
            center0 = clusters_sorted[0][:, 0].mean()  # 第0簇 x 坐标平均
            center1 = clusters_sorted[1][:, 0].mean()  # 第1簇 x 坐标平均
            center2 = clusters_sorted[2][:, 0].mean()  # 第2簇 x 坐标平均

            # 大车方向考虑锁孔
            if abs(center0 - center1) < 0.3:
                final_cluster = np.vstack([final_cluster, clusters_sorted[1]])
                if abs(center0 - center2) < 0.3:
                    final_cluster = np.vstack([final_cluster, clusters_sorted[2]])
        else:
            final_cluster = clusters_sorted[0]
        
        distance = max(final_cluster, key=lambda x: x[1])[1] - min(final_cluster, key=lambda x: x[1])[1]
        
        filtered = self._filter_points(pts, (2.5, 3.7), (-0.25, 0.2))
        if save_path:
            visualize_subset(filtered, final_cluster, distance, save_path=save_path)
        if save_roi_path:
            visualize_roi_points(pts, self.roi_x, self.roi_y, distance=distance, save_path=save_roi_path, title="ROI Points")
        
        print(f"max:{max(final_cluster, key=lambda x: x[1])[1]}, min: {min(final_cluster, key=lambda x: x[1])[1]}")
        return distance


def get_laser_type_from_filename(filename):
    """
    根据文件名获取激光雷达类型
    文件名格式: laser_XX.npy
    """
    import re
    # 从文件名中提取数字
    match = re.search(r'laser_(\d+)\.npy', filename)
    if match:
        laser_num = int(match.group(1))
        # laser_40.npy 和 laser_43.npy 设置为 type=1
        if laser_num in [40, 43]:
            return 1
    # 其他文件设置为 type=0
    return 0

def get_laser_name_from_filename(filename):
    """
    根据文件名获取激光雷达类型
    文件名格式: laser_XX.npy
    """
    import re
    # 从文件名中提取数字
    match = re.search(r'laser_(\d+)\.npy', filename)
    if match:
        laser_num = int(match.group(1))
        # laser_41.npy 和 laser_44.npy 设置为 type=1
        if laser_num in [41, 44]:
            return True
    # 其他文件设置为 type=0
    return False


def get_L6_from_filename(filename):
    """
    根据文件名获取激光雷达类型
    文件名格式: laser_XX.npy
    """
    import re
    # 从文件名中提取数字
    match = re.search(r'laser_(\d+)\.npy', filename)
    if match:
        laser_num = int(match.group(1))
        # laser_41.npy 和 laser_44.npy 设置为 type=1
        if laser_num in [40]:
            return True
    # 其他文件设置为 type=0
    return False



def save_distances_to_txt(results, output_root, filename="distances.txt"):
    """
    将L6-L11的偏移距离按L6, L7, L8, L9, L10, L11顺序保存到txt文件中
    
    Args:
        results: batch_process_folder返回的结果列表
        output_root: 输出根目录
        filename: 输出文件名
    """
    # 新增的映射：按照L6, L7, L8, L9, L10, L11顺序
    txt_order_mapping = {
        'laser_40.npy': ('L6', 0),
        'laser_41.npy': ('L7', 1),
        'laser_42.npy': ('L8', 2),
        'laser_43.npy': ('L9', 3),
        'laser_44.npy': ('L10', 4),
        'laser_45.npy': ('L11', 5)
    }
    
    # 收集数据
    distances_data = []
    for result in results:
        filename_key = result['filename']
        if filename_key in txt_order_mapping:
            laser_name, weight = txt_order_mapping[filename_key]
            distances_data.append({
                'laser_name': laser_name,
                'distance': result['distance'],
                'weight': weight
            })
    
    # 按照L6, L7, L8, L9, L10, L11顺序排序
    distances_data.sort(key=lambda x: x['weight'])
    
    # 按指定顺序提取距离
    distances_list = []
    for data in distances_data:
        distances_list.append(f"{data['distance']:.4f}")
    
    # 如果缺少某些激光，用0填充
    while len(distances_list) < 6:
        distances_list.append("0.0000")
    
    # 将所有距离用空格连接
    distances_str = " ".join(distances_list)
    
    # 写入txt文件
    txt_path = os.path.join(output_root, filename)
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(distances_str)
    
    print(f"✅ 距离已保存到: {txt_path}")
    print(f"   顺序: L6, L7, L8, L9, L10, L11")
    print(f"   数值: {distances_str}")
    
    return txt_path, distances_str


def create_path1_summary_figure_custom_order(results, output_root, cols=3, figsize=(20, 15)):
    """
    创建所有path1图片的汇总大图，按照指定顺序排列：L11, L10, L9, L6, L7, L8
    
    Args:
        results: batch_process_folder返回的结果列表
        output_root: 输出根目录
        cols: 每行的图片数量
        figsize: 汇总大图的尺寸
    """
    # 保持原来的映射不变，用于汇总大图
    summary_order_mapping = {
        'laser_45.npy': ('L11', 0),   # 最高优先级
        'laser_44.npy': ('L10', 1),
        'laser_43.npy': ('L9', 2),
        'laser_40.npy': ('L6', 3),
        'laser_41.npy': ('L7', 4),
        'laser_42.npy': ('L8', 5)
    }
    
    # 收集所有path1图片路径和相关信息
    image_data = []  # 存储(路径, 激光名称, 排序权重)
    
    for result in results:
        filename = result['filename']
        if filename not in summary_order_mapping:
            continue  # 跳过不在指定顺序中的文件
            
        file_output_dir = result['output_dir']
        path1_image_path = os.path.join(file_output_dir, IMG_ALL_POINTS)
        
        if os.path.exists(path1_image_path):
            laser_name, weight = summary_order_mapping[filename]
            label = f"{laser_name} (All Points)"
            
            image_data.append({
                'path': path1_image_path,
                'label': label,
                'weight': weight,
                'laser_name': laser_name
            })
        else:
            print(f"警告: 未找到图片 {path1_image_path}")
    
    if not image_data:
        print("没有找到任何符合条件的path1图片")
        return
    
    # 按照指定顺序排序
    image_data.sort(key=lambda x: x['weight'])
    
    # 提取排序后的路径和标签
    path1_images = [item['path'] for item in image_data]
    labels = [item['label'] for item in image_data]
    
    # 计算行数
    n_images = len(path1_images)
    rows = (n_images + cols - 1) // cols  # 向上取整
    
    # 创建汇总大图
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    
    # 创建网格，使用更紧凑的间距
    gs = fig.add_gridspec(rows, cols, wspace=0.05, hspace=0.05)
    
    for i, (img_path, label) in enumerate(zip(path1_images, labels)):
        row = i // cols
        col = i % cols
        
        if row < rows:  # 安全检查
            ax = fig.add_subplot(gs[row, col])
            
            try:
                # 读取图片
                img = Image.open(img_path)
                ax.imshow(img)
                
                # 根据不同的激光器设置不同颜色的标题
                laser_name = image_data[i]['laser_name']
                title_color = {
                    'L11': '#FF4500',  # 橙红
                    'L10': '#4169E1',  # 皇家蓝
                    'L9': '#228B22',   # 森林绿
                    'L6': '#DC143C',   # 深红
                    'L7': '#9400D3',   # 深紫
                    'L8': '#FF1493'    # 深粉红
                }.get(laser_name, 'black')  # 默认为黑色
                
                ax.set_title(label, fontsize=14, pad=6, color=title_color)
                ax.axis('off')
            except Exception as e:
                print(f"无法加载图片 {img_path}: {e}")
                ax.text(0.5, 0.5, f"加载失败\n{os.path.basename(img_path)}", 
                       ha='center', va='center', transform=ax.transAxes, fontsize=8)
                ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(n_images, rows * cols):
        row = i // cols
        col = i % cols
        if row < rows:  # 安全检查
            ax = fig.add_subplot(gs[row, col])
            ax.axis('off')
    
    # 保存汇总大图
    summary_path = os.path.join(output_root, 'path1_summary_ordered.png')
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 已创建指定顺序的Path1汇总大图: {summary_path}")
    
    return summary_path


def create_path2_summary_figure_custom_order(results, output_root, cols=3, figsize=(20, 15)):
    """
    创建所有path2图片的汇总大图，按照指定顺序排列：L11, L10, L9, L6, L7, L8
    
    Args:
        results: batch_process_folder返回的结果列表
        output_root: 输出根目录
        cols: 每行的图片数量
        figsize: 汇总大图的尺寸
    """
    # 保持原来的映射不变，用于汇总大图
    summary_order_mapping = {
        'laser_45.npy': ('L11', 0),   # 最高优先级
        'laser_44.npy': ('L10', 1),
        'laser_43.npy': ('L9', 2),
        'laser_40.npy': ('L6', 3),
        'laser_41.npy': ('L7', 4),
        'laser_42.npy': ('L8', 5)
    }
    
    # 收集所有path2图片路径和相关信息
    image_data = []  # 存储(路径, 激光名称, 距离, 排序权重)
    
    for result in results:
        filename = result['filename']
        if filename not in summary_order_mapping:
            continue  # 跳过不在指定顺序中的文件
            
        file_output_dir = result['output_dir']
        path2_image_path = os.path.join(file_output_dir, IMG_DETECT_RESULT)
        
        if os.path.exists(path2_image_path):
            laser_name, weight = summary_order_mapping[filename]
            distance = result['distance']
            label = f"{laser_name}\nDist: {distance:.3f}m"
            
            image_data.append({
                'path': path2_image_path,
                'label': label,
                'weight': weight,
                'laser_name': laser_name,
                'distance': distance
            })
        else:
            print(f"警告: 未找到图片 {path2_image_path}")
    
    if not image_data:
        print("没有找到任何符合条件的path2图片")
        return
    
    # 按照指定顺序排序
    image_data.sort(key=lambda x: x['weight'])
    
    # 提取排序后的路径和标签
    path2_images = [item['path'] for item in image_data]
    labels = [item['label'] for item in image_data]
    
    # 计算行数
    n_images = len(path2_images)
    rows = (n_images + cols - 1) // cols  # 向上取整
    
    # 创建汇总大图
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    
    # 创建网格，使用更紧凑的间距
    gs = fig.add_gridspec(rows, cols, wspace=0.05, hspace=0.05)
    
    for i, (img_path, label) in enumerate(zip(path2_images, labels)):
        row = i // cols
        col = i % cols
        
        if row < rows:  # 安全检查
            ax = fig.add_subplot(gs[row, col])
            
            try:
                # 读取图片
                img = Image.open(img_path)
                ax.imshow(img)
                
                # 根据不同的激光器设置不同颜色的标题
                laser_name = image_data[i]['laser_name']
                title_color = {
                    'L11': '#FF4500',  # 橙红
                    'L10': '#4169E1',  # 皇家蓝
                    'L9': '#228B22',   # 森林绿
                    'L6': '#DC143C',   # 深红
                    'L7': '#9400D3',   # 深紫
                    'L8': '#FF1493'    # 深粉红
                }.get(laser_name, 'black')  # 默认为黑色
                
                ax.set_title(label, fontsize=14, pad=6, color=title_color)
                ax.axis('off')
            except Exception as e:
                print(f"无法加载图片 {img_path}: {e}")
                ax.text(0.5, 0.5, f"加载失败\n{os.path.basename(img_path)}", 
                       ha='center', va='center', transform=ax.transAxes, fontsize=8)
                ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(n_images, rows * cols):
        row = i // cols
        col = i % cols
        if row < rows:  # 安全检查
            ax = fig.add_subplot(gs[row, col])
            ax.axis('off')
    
    # 保存汇总大图
    summary_path = os.path.join(output_root, 'path2_summary_ordered.png')
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 已创建指定顺序的Path2汇总大图: {summary_path}")
    
    return summary_path


def _laser_id_from_filename(filename: str):
    m = re.search(r"laser_(\d+)", filename, re.IGNORECASE)
    return int(m.group(1)) if m else None


_DEFAULT_CONFIG = None  # 延迟加载，首次使用时从 configs/655.py 读取


def _get_default_config():
    """优先读 configs/655.py 作为默认配置，不存在则返回 None。"""
    global _DEFAULT_CONFIG
    if _DEFAULT_CONFIG is None:
        try:
            _cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "655.py")
            from config_base import load_from_file
            _DEFAULT_CONFIG = load_from_file(_cfg_path)
        except Exception:
            pass
    return _DEFAULT_CONFIG


# 输出图片文件名常量
IMG_ALL_POINTS = "all_points.png"       # 全点云 + ROI 高亮（原 1.png）
IMG_DETECT_RESULT = "detect_result.png" # 叠偏检测结果（原 2.png）
IMG_ROI_POINTS = "roi_points.png"       # ROI 局部点云图


def batch_process_folder(
    input_folder,
    output_root=None,
    container_height=2.9,
    frame=5,
    create_summary=True,
    file_pattern="*.npy",
    write_to_disk=True,
    only_filenames: list[str] | None = None,
    config=None,
):
    """
    批量处理单个文件夹中的所有.npy文件

    Args:
        input_folder: 输入文件夹路径
        output_root: 输出根目录（write_to_disk 为 True 时必填）
        container_height: 集装箱高度
        frame: 每次叠加的帧数
        create_summary: 是否创建汇总大图
        file_pattern: 仅处理匹配该 fnmatch 模式的文件，例如 laser_*.npy
        write_to_disk: False 时不创建目录、不写 PNG，结果中带 pil_1 / pil_2（内存图）
        only_filenames: 若给定基准名列表，则只处理这些文件
        config: AntiBowlingConfig 实例；None 时自动加载 configs/655.py 的默认值
    """
    if config is None:
        config = _get_default_config()

    if write_to_disk:
        if not output_root:
            raise ValueError("batch_process_folder: output_root 在 write_to_disk=True 时不能为空")
        os.makedirs(output_root, exist_ok=True)

    npy_files: list[str] = []
    if only_filenames:
        for fn in sorted(only_filenames):
            if not str(fn).endswith(".npy"):
                continue
            fp = os.path.join(input_folder, fn)
            if os.path.isfile(fp):
                npy_files.append(fn)
    else:
        for file in sorted(os.listdir(input_folder)):
            if not file.endswith(".npy"):
                continue
            if not fnmatch.fnmatch(file, file_pattern):
                continue
            npy_files.append(file)

    print(f"🔍 在文件夹 {os.path.basename(input_folder)} 中找到 {len(npy_files)} 个.npy文件")

    results = []

    for filename in npy_files:
        print(f"  处理文件: {filename}")

        laser_id = _laser_id_from_filename(filename)

        # ── 从 config 确定各标志位 ─────────────────────────────────────────
        if config is not None:
            file_type = 1 if (laser_id in config.gantry_ids) else 0
            need_Mirror = laser_id in config.mirror_ids
            need_treatment = laser_id in config.treatment_ids
        else:
            file_type = get_laser_type_from_filename(filename)
            need_Mirror = get_laser_name_from_filename(filename)
            need_treatment = get_L6_from_filename(filename)

        print(f"    laser_type={file_type}, mirror={need_Mirror}, treatment={need_treatment}")

        # ── 从 config 取 ROI 参数 ────────────────────────────────────────────
        if config is not None:
            roi_x, roi_y = config.get_roi(laser_id if laser_id is not None else -1, container_height)
            type_cfg = config.laser_gantry if file_type == 1 else config.laser_trolley
            min_x_span = type_cfg.min_x_span
            max_dist = type_cfg.max_dist
            container_height_roi_x = config.container_height_roi_x
            container_height_roi_y = config.container_height_roi_y
            container_height_threshold = config.container_height_threshold
        else:
            # 兜底硬编码（仅在配置文件加载失败时使用）
            if file_type == 0 and container_height == 2.9:
                roi_x, roi_y = (3.4, 3.6), (-0.3, 0.1)
            elif file_type == 1 and container_height == 2.9:
                roi_x, roi_y = (3.1, 3.4), (-0.2, 0.1)
            elif file_type == 0 and container_height == 2.6:
                roi_x, roi_y = (3.25, 3.5), (-0.3, 0.1)
            elif file_type == 1 and container_height == 2.6:
                roi_x, roi_y = (2.8, 3.1), (-0.2, 0.1)
            else:
                roi_x, roi_y = (3.4, 5), (-0.25, 0.25)
            min_x_span = 0.5
            max_dist = 0.01
            container_height_roi_x = (0, 4)
            container_height_roi_y = (-0.5, 0.5)
            container_height_threshold = 3.2

        # ── 路径 ─────────────────────────────────────────────────────────────
        file_path = os.path.join(input_folder, filename)
        file_basename = os.path.splitext(filename)[0]
        path_all_pts: str | io.BytesIO
        path_detect: str | io.BytesIO
        path_roi_pts: str | io.BytesIO
        if write_to_disk:
            assert output_root is not None
            file_output_dir = os.path.join(output_root, file_basename)
            os.makedirs(file_output_dir, exist_ok=True)
            path_all_pts = os.path.join(file_output_dir, IMG_ALL_POINTS)
            path_detect = os.path.join(file_output_dir, IMG_DETECT_RESULT)
            path_roi_pts = os.path.join(file_output_dir, IMG_ROI_POINTS)
        else:
            file_output_dir = None
            path_all_pts = io.BytesIO()
            path_detect = io.BytesIO()
            path_roi_pts = io.BytesIO()

        # ── 检测 ─────────────────────────────────────────────────────────────
        pts = np.load(file_path)
        detector = SinglePositionDetector(
            type=file_type,
            max_dist=max_dist,
            roi_x=roi_x,
            roi_y=roi_y,
            min_x_span=min_x_span,
            container_height_roi_x=container_height_roi_x,
            container_height_roi_y=container_height_roi_y,
            container_height_threshold=container_height_threshold,
            need_Mirror=need_Mirror,
            need_treatment=need_treatment,
        )

        print(f"    计算堆叠偏差距离...")
        distance = detector.detect(
            pts,
            save_path=path_detect,
            save_all_path=path_all_pts,
            save_roi_path=path_roi_pts,
        )

        pil_1 = pil_2 = pil_3 = None
        if (
            not write_to_disk
            and isinstance(path_detect, io.BytesIO)
            and isinstance(path_all_pts, io.BytesIO)
            and isinstance(path_roi_pts, io.BytesIO)
        ):
            path_detect.seek(0)
            if path_detect.getbuffer().nbytes > 0:
                pil_2 = Image.open(path_detect).convert("RGB")
            path_all_pts.seek(0)
            if path_all_pts.getbuffer().nbytes > 0:
                pil_1 = Image.open(path_all_pts).convert("RGB")
            path_roi_pts.seek(0)
            if path_roi_pts.getbuffer().nbytes > 0:
                pil_3 = Image.open(path_roi_pts).convert("RGB")

        result = {
            "filename": filename,
            "laser_id": laser_id,
            "type": file_type,
            "container_height": container_height,
            "distance": distance,
            "output_dir": file_output_dir,
            "roi_x": roi_x,
            "roi_y": roi_y,
            "pil_1": pil_1,   # all_points
            "pil_2": pil_2,   # detect_result
            "pil_3": pil_3,   # roi_points
        }
        results.append(result)

        print(f"    检测距离: {distance:.4f} m")

    if create_summary and results and write_to_disk and output_root:
        create_path1_summary_figure_custom_order(results, output_root)
        create_path2_summary_figure_custom_order(results, output_root)
        folder_name = os.path.basename(os.path.normpath(output_root))
        save_distances_to_txt(results, output_root, filename=f"{folder_name}.txt")

    return results


def export_results_to_folder(results, output_root, create_summary=True):
    """
    将内存中的 pil_1 / pil_2 / pil_3 写入 output_root（与 batch_process_folder 磁盘结构一致），并可选生成汇总与 txt。
    """
    if not results:
        return
    os.makedirs(output_root, exist_ok=True)
    for r in results:
        base = os.path.splitext(r["filename"])[0]
        sub = os.path.join(output_root, base)
        os.makedirs(sub, exist_ok=True)
        p1 = r.get("pil_1")
        p2 = r.get("pil_2")
        p3 = r.get("pil_3")
        if p1 is not None:
            p1.save(os.path.join(sub, IMG_ALL_POINTS))
        if p2 is not None:
            p2.save(os.path.join(sub, IMG_DETECT_RESULT))
        if p3 is not None:
            p3.save(os.path.join(sub, IMG_ROI_POINTS))
        r["output_dir"] = sub
    if create_summary and results:
        create_path1_summary_figure_custom_order(results, output_root)
        create_path2_summary_figure_custom_order(results, output_root)
        folder_name = os.path.basename(os.path.normpath(output_root))
        save_distances_to_txt(results, output_root, filename=f"{folder_name}.txt")


def batch_process_all_folders(root_input_dir, root_output_dir, container_height=2.9, create_summary=True,
                               process_subfolders=True, file_pattern="laser_*.npy"):
    """
    批量处理根目录下的所有子文件夹
    
    Args:
        root_input_dir: 根输入目录，包含多个子文件夹
        root_output_dir: 根输出目录
        container_height: 集装箱高度
        create_summary: 是否为每个文件夹创建汇总大图
        process_subfolders: 是否处理子文件夹
        file_pattern: 文件匹配模式
    """
    # 确保输出根目录存在
    os.makedirs(root_output_dir, exist_ok=True)
    
    all_results = []
    total_folders = 0
    total_files = 0
    start_time = time.time()
    
    # 收集要处理的文件夹
    folders_to_process = []
    
    if process_subfolders:
        # 获取所有子文件夹
        for item in os.listdir(root_input_dir):
            item_path = os.path.join(root_input_dir, item)
            if os.path.isdir(item_path):
                # 检查文件夹中是否有.npy文件
                npy_files = [
                    f for f in os.listdir(item_path)
                    if f.endswith('.npy') and fnmatch.fnmatch(f, file_pattern)
                ]
                if npy_files:
                    folders_to_process.append((item_path, item, len(npy_files)))
    else:
        # 只处理当前目录
        npy_files = [
            f for f in os.listdir(root_input_dir)
            if f.endswith('.npy') and fnmatch.fnmatch(f, file_pattern)
        ]
        if npy_files:
            folders_to_process.append((root_input_dir, os.path.basename(root_input_dir), len(npy_files)))
    
    if not folders_to_process:
        print(f"❌ 在 {root_input_dir} 中未找到包含.npy文件的文件夹")
        return
    
    print(f"📁 找到 {len(folders_to_process)} 个包含.npy文件的文件夹")
    
    # 处理每个文件夹
    for i, (folder_path, folder_name, file_count) in enumerate(folders_to_process, 1):
        print(f"\n{'='*60}")
        print(f"📂 处理文件夹 {i}/{len(folders_to_process)}: {folder_name}")
        print(f"   路径: {folder_path}")
        print(f"   包含 {file_count} 个.npy文件")
        print(f"{'='*60}")
        
        # 创建对应的输出文件夹
        folder_output_dir = os.path.join(root_output_dir, folder_name)
        
        # 处理当前文件夹
        try:
            results = batch_process_folder(
                input_folder=folder_path,
                output_root=folder_output_dir,
                container_height=container_height,
                frame=1,
                create_summary=create_summary,
                file_pattern=file_pattern,
            )
            
            all_results.extend(results)
            total_folders += 1
            total_files += len(results)
            
            print(f"✅ 完成处理: {folder_name}")
            
        except Exception as e:
            print(f"❌ 处理文件夹 {folder_name} 时出错: {str(e)}")
            continue
    
    end_time = time.time()
    total_time = end_time - start_time
    
    # 生成总报告
    generate_summary_report(all_results, root_output_dir, total_folders, total_files, total_time)
    
    return all_results


def generate_summary_report(results, output_root, total_folders, total_files, total_time):
    """
    生成处理结果汇总报告
    """
    report_path = os.path.join(output_root, 'batch_processing_summary.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("批量处理结果汇总报告\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"📊 处理统计\n")
        f.write(f"   处理的文件夹总数: {total_folders}\n")
        f.write(f"   处理的文件总数: {total_files}\n")
        f.write(f"   总处理时间: {total_time:.2f} 秒\n")
        f.write(f"   平均每个文件处理时间: {total_time/max(1, total_files):.3f} 秒\n\n")
        
        f.write(f"📁 文件夹处理详情:\n")
        f.write("-" * 80 + "\n")
        
        # 按文件夹分组
        folder_results = {}
        for result in results:
            folder_name = os.path.basename(os.path.dirname(result['output_dir']))
            if folder_name not in folder_results:
                folder_results[folder_name] = []
            folder_results[folder_name].append(result)
        
        for i, (folder_name, folder_result) in enumerate(folder_results.items(), 1):
            f.write(f"{i:3d}. 文件夹: {folder_name}\n")
            f.write(f"    文件数: {len(folder_result)}\n")
            
            # 计算距离统计
            distances = [r['distance'] for r in folder_result if r['distance'] >= 0]
            if distances:
                avg_dist = np.mean(distances)
                max_dist = np.max(distances)
                min_dist = np.min(distances)
                f.write(f"    有效距离数量: {len(distances)}\n")
                f.write(f"    平均距离: {avg_dist:.4f}m\n")
                f.write(f"    最大距离: {max_dist:.4f}m\n")
                f.write(f"    最小距离: {min_dist:.4f}m\n")
            
            f.write(f"    {'-'*40}\n")
        
        # 激光器类型统计
        type_0_files = [r for r in results if r['type'] == 0]
        type_1_files = [r for r in results if r['type'] == 1]
        
        f.write("\n🔧 激光器类型统计:\n")
        f.write("-" * 80 + "\n")
        f.write(f"   小车方向(type=0)文件数: {len(type_0_files)}\n")
        f.write(f"   大车方向(type=1)文件数: {len(type_1_files)}\n")
        
        if type_0_files:
            distances_0 = [r['distance'] for r in type_0_files if r['distance'] > 0]
            if distances_0:
                f.write(f"   小车方向平均距离: {np.mean(distances_0):.4f}m\n")
                f.write(f"   小车方向最大距离: {np.max(distances_0):.4f}m\n")
                f.write(f"   小车方向最小距离: {np.min(distances_0):.4f}m\n")
        
        if type_1_files:
            distances_1 = [r['distance'] for r in type_1_files if r['distance'] > 0]
            if distances_1:
                f.write(f"   大车方向平均距离: {np.mean(distances_1):.4f}m\n")
                f.write(f"   大车方向最大距离: {np.max(distances_1):.4f}m\n")
                f.write(f"   大车方向最小距离: {np.min(distances_1):.4f}m\n")
        
        # 距离分布
        f.write("\n📈 距离分布:\n")
        f.write("-" * 80 + "\n")
        valid_distances = [r['distance'] for r in results if r['distance'] >= 0]
        if valid_distances:
            f.write(f"   有效距离数量: {len(valid_distances)}/{len(results)}\n")
            f.write(f"   总平均距离: {np.mean(valid_distances):.4f}m\n")
            
            # 距离范围统计
            ranges = [(-1, 0), (0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, float('inf'))]
            range_labels = ['遮挡/无效', '0-0.1m', '0.1-0.3m', '0.3-0.5m', '0.5-1.0m', '>1.0m']
            
            for (low, high), label in zip(ranges, range_labels):
                if low == -1:
                    count = len([d for d in valid_distances if d <= 0])
                elif high == float('inf'):
                    count = len([d for d in valid_distances if d >= low])
                else:
                    count = len([d for d in valid_distances if low <= d < high])
                
                percentage = (count / len(valid_distances)) * 100 if valid_distances else 0
                f.write(f"   {label}: {count}个 ({percentage:.1f}%)\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("处理完成时间: " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        f.write("=" * 80 + "\n")
    
    print(f"\n📄 汇总报告已保存到: {report_path}")


def process_single_folder():
    """处理单个文件夹（保持原功能）"""
    # 单个文件夹处理模式
    input_folder = r"E:\work\port\datasets\12-13\2d_laser-40尺2.9m"  # 输入文件夹路径
    output_root = r"E:\work\port\datasets\12-13\2d_laser-40尺2.9m"  # 输出根目录
    
    # 设置集装箱高度
    container_height = 2.9
    time1 = time.time()
    
    # 批量处理
    results = batch_process_folder(
        input_folder=input_folder,
        output_root=output_root,
        container_height=container_height,
        frame=1,
        create_summary=True
    )
    
    time2 = time.time()
    print(f"\n⏱️ 总处理时间: {time2-time1:.2f} 秒")
    print(f"\n✅ 批量处理完成！共处理 {len(results)} 个文件。")
    print(f"结果保存在: {output_root}")


def process_all_folders():
    """批量处理所有文件夹"""
    # 设置根目录
    root_input_dir = r"E:\work\port\data\diexiang\3-12\第2组-全部未上报\第2组-全部未上报\2D激光"  # 输入文件夹路径
    root_output_dir = r"E:\work\port\data\diexiang\3-12\第2组-全部未上报\第2组-全部未上报\2D激光_result3"  # 输出根目录

    
    # 设置集装箱高度
    container_height = 2.6
    
    print("=" * 80)
    print("批量处理程序启动")
    print("=" * 80)
    print(f"输入根目录: {root_input_dir}")
    print(f"输出根目录: {root_output_dir}")
    print(f"集装箱高度: {container_height}m")
    print(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # 批量处理所有文件夹
    all_results = batch_process_all_folders(
        root_input_dir=root_input_dir,
        root_output_dir=root_output_dir,
        container_height=container_height,
        create_summary=True,
        process_subfolders=True
    )
    
    print("\n" + "=" * 80)
    print("🎉 批量处理完成！")
    print("=" * 80)


if __name__ == "__main__":
    # 选择处理模式
    print("请选择处理模式:")
    print("1. 处理单个文件夹")
    print("2. 批量处理所有子文件夹")
    process_all_folders()
    
    # choice = input("请输入选择 (1 或 2): ").strip()
    
    # if choice == "1":
    #     process_single_folder()
    # elif choice == "2":
    #     process_all_folders()
    # else:
    #     print("❌ 无效选择，程序退出")