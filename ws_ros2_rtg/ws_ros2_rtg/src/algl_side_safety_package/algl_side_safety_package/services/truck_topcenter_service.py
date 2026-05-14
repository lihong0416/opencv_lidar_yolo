import os, math, yaml, time
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
import cv2
import math

from scipy.signal import find_peaks
from sklearn.cluster import KMeans, DBSCAN

def crop_by_xyz(pcd, xyz_range):
    xmin, xmax, ymin, ymax, zmin, zmax = xyz_range
    pts = np.asarray(pcd.points)

    # print("点云范围：")
    # print("x:", pts[:, 0].min(), pts[:, 0].max())
    # print("y:", pts[:, 1].min(), pts[:, 1].max())
    # print("z:", pts[:, 2].min(), pts[:, 2].max())
    #
    # print("ROI范围：")
    # print(xmin, xmax, ymin, ymax, zmin, zmax)

    mask = (
            (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) &
            (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax) &
            (pts[:, 2] >= zmin) & (pts[:, 2] <= zmax)
    )

    pcd1 = pcd.select_by_index(np.where(mask)[0])
    return pcd1


def normalize(v):
    return v / np.linalg.norm(v)

def detect_and_save_clusters(
        pcd,
        eps=0.1,
        min_samples=10,
        min_cluster_size=200,
        save_dir=None   # ✅ 默认不保存
):
    pts = np.asarray(pcd.points)
    xy = pts[:, :2]
    # ==============================
    # DBSCAN 聚类
    # ==============================
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(xy)
    labels = db.labels_

    cluster_ids = set(labels)
    cluster_ids.discard(-1)  # 去掉噪声
    if len(cluster_ids) == 0:
        print("⚠️ 没有检测到有效cluster")
        return 0, labels, [], None
    # ==============================
    # 统计每个cluster大小
    # ==============================
    cluster_info = []
    for cid in cluster_ids:
        size = np.sum(labels == cid)

        if size >= min_cluster_size:
            cluster_info.append((cid, size))
    # 如果过滤后为空 → fallback 用最大cluster
    if len(cluster_info) == 0:
        for cid in cluster_ids:
            size = np.sum(labels == cid)
            cluster_info.append((cid, size))
    # ==============================
    # 按大小排序（大 → 小）
    # ==============================
    cluster_info.sort(key=lambda x: -x[1])
    # ==============================
    # 最大点云团
    # ==============================
    main_cid = cluster_info[0][0]
    main_mask = labels == main_cid
    main_pts = pts[main_mask]

    main_cluster_pcd = o3d.geometry.PointCloud()
    main_cluster_pcd.points = o3d.utility.Vector3dVector(main_pts)
    print(f"主cluster点数: {len(main_pts)}")
    # ==============================
    # 是否保存
    # ==============================
    saved_paths = []

    if save_dir is not None:
        save_dir = os.path.join(save_dir, 'clusters')
        os.makedirs(save_dir, exist_ok=True)

        for i, (cid, size) in enumerate(cluster_info):
            mask = labels == cid
            cluster_pts = pts[mask]

            cluster_pcd = o3d.geometry.PointCloud()
            cluster_pcd.points = o3d.utility.Vector3dVector(cluster_pts)

            save_path = os.path.join(save_dir, f"cluster_{i}.pcd")
            o3d.io.write_point_cloud(save_path, cluster_pcd)

            print(f"保存 cluster {i}: 点数={len(cluster_pts)} → {save_path}")
            saved_paths.append(save_path)

        o3d.io.write_point_cloud(
            os.path.join(save_dir, f"cluster_main.pcd"),
            main_cluster_pcd
        )
    # ==============================
    # 返回
    # ==============================
    num_clusters = len(cluster_info)
    valid_clusters = [cid for cid, _ in cluster_info]
    print(f"cluster 数量 : {num_clusters}")
    # return num_clusters, labels, valid_clusters, main_cluster_pcd
    return main_cluster_pcd


class SidePlaneEstimator:
    def __init__(self, config: dict | str):
        # 判断 cfg 是文件路径还是字典
        if isinstance(config, str):
            # 是字符串，作为文件路径加载
            with open(config, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            # 或者如果是 yaml 文件
            # import yaml
            # with open(cfg, 'r') as f:
            #     cfg = yaml.safe_load(f)
        elif isinstance(config, dict):
            # 已经是字典，直接使用
            pass
        else:
            raise TypeError(f"cfg 必须是文件路径或字典，当前类型: {type(config)}")
        # 法向估计时搜索邻域半径
        self.normal_radius = config["normal_radius"]
        # 最多用多少个邻居点
        self.normal_max_nn = config["normal_max_nn"]
        #
        self.x_max = config["x_max"]
        # print(self.x_max)
        # 点云连通分支的半径(聚类)
        self.connect_radius = config["connect_radius"]
        # 认为底部点的z范围
        self.bottom_height = config["bottom_height"]
        # 过滤太小的伪平面
        # self.min_yz_area = cfg.get("min_yz_area", 0.1)
        self.min_yz_area = 0.2
        # 过滤太小的伪平面
        self.max_yz_proportion = 10.0
        # 法向量角度阈值
        self.theta_deg = config.get("theta_deg", 10.0)
        self.cos_thresh = math.cos(math.radians(self.theta_deg))
        self.plane_dist = 0.01

    def fit_plane(self, pcd, category=None):

        plane, _ = pcd.segment_plane(
            distance_threshold=self.plane_dist,
            ransac_n=3,
            num_iterations=1000
        )

        normal = np.array(plane[:3])
        normal = normal / np.linalg.norm(normal)

        # ==========================
        # 统一方向：指向 +Z
        # ==========================
        if normal[2] < 0:
            normal = -normal

        if category is None:
            return normal
        else:
            return plane, normal

    def save_yz_projection_with_corner(
            self,
            final_pts: np.ndarray,
            xyz: np.ndarray,
            save_path: str,
            grid_res: float = 0.01
    ):
        """简单版本：Y轴从右到左，Z轴从下到上"""
        from PIL import Image, ImageDraw
        import numpy as np
        import os

        if final_pts is None or final_pts.shape[0] == 0 or xyz is None or len(xyz) < 3:
            return

        try:
            # 提取坐标
            yz = final_pts[:, 1:3]  # [Y, Z]

            # 计算范围
            y_min, z_min = yz.min(axis=0)
            y_max, z_max = yz.max(axis=0)

            # 添加边距
            margin = 0.1
            y_min -= (y_max - y_min) * margin
            y_max += (y_max - y_min) * margin
            z_min -= (z_max - z_min) * margin
            z_max += (z_max - z_min) * margin

            # 计算图像尺寸
            width = int((y_max - y_min) / grid_res) + 1
            height = int((z_max - z_min) / grid_res) + 1

            print(f"点云范围: Y[{y_min:.3f}, {y_max:.3f}], Z[{z_min:.3f}, {z_max:.3f}]")
            print(f"图片尺寸: {width}x{height}")

            # 创建图像
            img = Image.new('RGB', (width, height), 'black')
            draw = ImageDraw.Draw(img)

            # 绘制点云
            for point in yz:
                # 原始像素坐标
                x_original = int((point[0] - y_min) / grid_res)  # Y坐标 → 图片X
                y_original = int((point[1] - z_min) / grid_res)  # Z坐标 → 图片Y

                # 1. 反转Y轴：从右到左
                x = width - 1 - x_original
                # 2. 反转Z轴：从下到上
                y = height - 1 - y_original

                if 0 <= x < width and 0 <= y < height:
                    draw.point((x, y), 'white')

            # 绘制箱角点
            y0, z0 = xyz[1], xyz[2]
            print(f"箱角点: Y={y0:.3f}, Z={z0:.3f}")

            # 计算原始像素坐标
            x_original = int((y0 - y_min) / grid_res)
            y_original = int((z0 - z_min) / grid_res)

            # 应用同样的反转
            x_line = width - 1 - x_original  # 反转Y轴
            y_line = height - 1 - y_original  # 反转Z轴

            print(f"图片坐标: X={x_line}, Y={y_line}")

            # 绘制十字线
            draw.line([(x_line, 0), (x_line, height - 1)], 'red', width=2)  # 垂直线
            draw.line([(0, y_line), (width - 1, y_line)], 'red', width=2)  # 水平线

            # 保存
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            img.save(save_path, 'PNG')

            print(f"✓ 保存成功: {save_path}")

        except Exception as e:
            print(f"保存失败: {e}")
            import traceback
            traceback.print_exc()

    def find_xyz_by_yz_scan(
            self,
            final_pts: np.ndarray,
            grid_res: float = 0.01
    ):
        """
        final_pts: (N, 3) ndarray, [x, y, z]
        grid_res: YZ 平面栅格分辨率
        return: (x, y, z) or None
        """

        if final_pts.shape[0] == 0:
            return None

        # ================== 0. X 方向平均值 ==================
        x_mean = final_pts[:, 0].mean()

        # ================== 1. 投影到 YZ ==================
        yz = final_pts[:, 1:3]  # (y, z)

        y_min, z_min = yz.min(axis=0)
        y_max, z_max = yz.max(axis=0)

        # ================== 2. 构建二维掩码 ==================
        W = int(np.ceil((y_max - y_min) / grid_res)) + 1
        H = int(np.ceil((z_max - z_min) / grid_res)) + 1

        mask = np.zeros((H, W), dtype=np.uint8)

        y_idx = ((yz[:, 0] - y_min) / grid_res).astype(int)
        z_idx = ((yz[:, 1] - z_min) / grid_res).astype(int)

        mask[z_idx, y_idx] = 1

        # ================== 3. 判断起始边 ==================
        mid = W // 2
        left_cnt = mask[:, :mid].sum()
        right_cnt = mask[:, mid:].sum()

        start_from_left = left_cnt >= right_cnt
        half_width = W / 2

        # ================== 4. 从 z 小 → z 大 扫描 ==================
        for zi in range(H):
            row = mask[zi]

            if not row.any():
                continue

            y_indices = np.where(row > 0)[0]

            if start_from_left:
                # 从左往右
                # # 第一版
                # length = y_indices.max()
                # 第二版*
                length = y_indices.max() - y_indices.min()
                y_start = y_min
            else:
                # 从右往左
                # # 第一版
                # length = (W - 1) - y_indices.min()
                # 第二版*
                length = y_indices.max() - y_indices.min()
                y_start = y_max

            # ================== 5. 判断跨度 ==================
            if length > half_width:
                z_value = z_min + zi * grid_res
                return np.array([x_mean, y_start, z_value])

        return None

    def find_center_roi_stable(self, pcd, direction_vec):

        pts = np.asarray(pcd.points)[:, :2]

        if pts.shape[0] == 0:
            raise ValueError("点云为空")

        # =============================
        # Step1 方向归一化
        # =============================

        dir_y = direction_vec[:2]
        dir_y = dir_y / np.linalg.norm(dir_y)

        # 固定方向，避免镜像
        # if dir_y[1] < 0:
        #     dir_y = -dir_y

        dir_x = np.array([-dir_y[1], dir_y[0]])

        # =============================
        # Step2 投影到横向
        # =============================

        xs = pts @ dir_x

        xs = xs.reshape(-1, 1)

        # =============================
        # Step3 两根梁聚类
        # =============================

        kmeans = KMeans(n_clusters=2, n_init=10)
        labels = kmeans.fit_predict(xs)

        centers = kmeans.cluster_centers_.flatten()

        centers.sort()

        left_x, right_x = centers

        center_x = (left_x + right_x) * 0.5

        # =============================
        # Step4 中心线
        # =============================

        center_point = center_x * dir_x

        line_dir = dir_y

        x0, y0 = center_point
        dx, dy = line_dir

        A = dy
        B = -dx
        C = dx * y0 - dy * x0

        # =============================
        # Step5 主梁线
        # =============================

        beam_lines = []

        ys = pts @ dir_y

        y_min = ys.min()
        y_max = ys.max()

        for xp in [left_x, right_x]:
            p1 = xp * dir_x + y_min * dir_y
            p2 = xp * dir_x + y_max * dir_y

            beam_lines.append((p1, p2))

        result = {
            "center_line": {
                "point": center_point,
                "direction": line_dir,
                "equation": [A, B, C]
            },
            "beam_x": [left_x, right_x]
        }

        return result

    # ============================================
    # 可视化函数（已增强：支持 line_eq + 多条线）
    # ============================================
    def draw_pcd_direction_image(
            self,
            pcd,
            direction_vec=None,
            img_size=800,
            padding=50,
            arrow_scale=200,
            save_path=None,
            line_eq=None,
            extra_lines=None,
    ):

        pts = np.asarray(pcd.points)

        if pts.shape[0] == 0:
            print("点云为空，无法绘制")
            return None

        xy = pts[:, :2]

        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)

        width = xmax - xmin
        height = ymax - ymin
        scale = (img_size - 2 * padding) / max(width, height)

        img = np.zeros((img_size, img_size, 3), dtype=np.uint8)

        # ==============================
        # 点云投影
        # ==============================
        pts_img = (xy - [xmin, ymin]) * scale + padding
        pts_img = pts_img.astype(np.int32)
        pts_img[:, 1] = img_size - pts_img[:, 1]

        for p in pts_img:
            cv2.circle(img, tuple(p), 1, (255, 255, 255), -1)

        # ==============================
        # 中心点
        # ==============================
        center_xy = xy.mean(axis=0)
        center_img = (center_xy - [xmin, ymin]) * scale + padding
        center_img = center_img.astype(np.int32)
        center_img[1] = img_size - center_img[1]

        cv2.circle(img, tuple(center_img), 6, (0, 255, 0), -1)

        # ==============================
        # 画中心线（优先）
        # ==============================
        if line_eq is not None:

            if len(line_eq) == 3:
                a, b, c = line_eq

                if abs(b) > 1e-6:
                    x_vals = np.array([xmin, xmax])
                    y_vals = (-a * x_vals - c) / b
                else:
                    x_val = -c / a
                    x_vals = np.array([x_val, x_val])
                    y_vals = np.array([ymin, ymax])

                line_pts = np.stack([x_vals, y_vals], axis=1)

                line_img = (line_pts - [xmin, ymin]) * scale + padding
                line_img = line_img.astype(np.int32)
                line_img[:, 1] = img_size - line_img[:, 1]

                cv2.line(img, tuple(line_img[0]), tuple(line_img[1]), (255, 0, 0), 2)

        # ==============================
        # 画主梁（多条线）
        # ==============================
        if extra_lines is not None:
            for (p1, p2) in extra_lines:
                line_pts = np.stack([p1, p2], axis=0)

                line_img = (line_pts - [xmin, ymin]) * scale + padding
                line_img = line_img.astype(np.int32)
                line_img[:, 1] = img_size - line_img[:, 1]

                cv2.line(img, tuple(line_img[0]), tuple(line_img[1]), (0, 255, 255), 2)

        # ==============================
        # 方向箭头（备用）
        # ==============================
        elif direction_vec is not None:

            direction_vec = np.array(direction_vec[:2])
            norm = np.linalg.norm(direction_vec)

            if norm > 0:
                direction_vec = direction_vec / norm
                arrow_end = center_xy + direction_vec * (arrow_scale / scale)

                arrow_end_img = (arrow_end - [xmin, ymin]) * scale + padding
                arrow_end_img = arrow_end_img.astype(np.int32)
                arrow_end_img[1] = img_size - arrow_end_img[1]

                cv2.arrowedLine(
                    img,
                    tuple(center_img),
                    tuple(arrow_end_img),
                    (0, 0, 255),
                    3,
                    tipLength=0.2,
                )

        # ==============================
        # 保存
        # ==============================
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            ext = os.path.splitext(save_path)[1]
            success, buffer = cv2.imencode(ext, img)
            if success:
                buffer.tofile(save_path)
                print("图片保存成功:", save_path)

        return img

    def find_frame_center_roi(
            self,
            pcd,
            direction_vec,
            save_dir=r"./find_frame_center_roi",
            bin_size=0.015,
            length_thresh_ratio=0.5   # ⭐新增：长度判定阈值比例
    ):

        # ==============================
        # Step0：可视化原始点云
        # ==============================
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            self.draw_pcd_direction_image(
                pcd, direction_vec,
                save_path=os.path.join(save_dir, '1.jpg')
            )

        pts = np.asarray(pcd.points)[:, :2]
        if pts.shape[0] == 0:
            raise ValueError("点云为空")


        # ==============================
        # Step1：旋转坐标系
        # ==============================
        dir_y = direction_vec[:2]
        dir_y /= np.linalg.norm(dir_y)

        dir_x = np.array([-dir_y[1], dir_y[0]])
        R = np.vstack([dir_x, dir_y])

        pts_new = pts @ R.T
        xs = pts_new[:, 0]
        ys = pts_new[:, 1]

        # ==============================
        # Step2：预设中心
        # ==============================
        preset_center_x = 0.5 * (xs.min() + xs.max())

        # ==============================
        # Step3：预设长度（用于过滤）
        # ==============================
        preset_length = ys.max() - ys.min()
        length_thresh = preset_length * length_thresh_ratio

        print(f"预设长度: {preset_length}, 阈值: {length_thresh}")

        # ==============================
        # Step4：bin统计连续长度
        # ==============================
        x_min, x_max = xs.min(), xs.max()
        bins = np.arange(x_min, x_max + bin_size, bin_size)
        bin_centers = (bins[:-1] + bins[1:]) / 2

        lengths = np.zeros(len(bin_centers))

        gap_thresh = 0.5

        for i in range(len(bin_centers)):
            x_left = bins[i]
            x_right = bins[i + 1]

            mask = (xs >= x_left) & (xs < x_right)
            ys_bin = ys[mask]

            if len(ys_bin) < 10:
                continue

            ys_sorted = np.sort(ys_bin)[::-1]

            y_start = ys_sorted[0]

            length = 0
            last_y = y_start

            for j in range(1, len(ys_sorted)):
                gap = ys_sorted[j - 1] - ys_sorted[j]

                if gap > gap_thresh:
                    length = last_y - ys_sorted[j - 1]
                    break
                last_y = ys_sorted[j]
            else:
                length = y_start - ys_sorted[-1]

            # 小于预设长度过滤
            if length < length_thresh:
                length = 0

            lengths[i] = length

        # ==============================
        # Step5：平滑
        # ==============================
        smooth_lengths = np.convolve(lengths, np.ones(3) / 3, mode='same')

        if smooth_lengths.max() == 0:
            raise RuntimeError("长度统计失败")

        # ==============================
        # Step6：直接找最近满足条件的 bin（无平滑）
        # ==============================

        valid_mask = lengths > length_thresh

        left_indices = np.where((bin_centers < preset_center_x) & valid_mask)[0]
        right_indices = np.where((bin_centers > preset_center_x) & valid_mask)[0]

        if len(left_indices) == 0 or len(right_indices) == 0:
            raise RuntimeError("左右主梁不完整")

        # ⭐关键：找“最靠近中心”的第一个有效 bin
        left_idx = left_indices[-1]   # 左边最靠近 center 的（最大 x）
        right_idx = right_indices[0]   # 右边最靠近 center 的（最小 x）

        left_peak_x = bin_centers[left_idx]
        right_peak_x = bin_centers[right_idx]

        x_peaks = np.array([left_peak_x, right_peak_x])

        # ==============================
        # Step7：主梁中心（局部修正）
        # ==============================
        beam_centers = []

        window = bin_size * 5

        for xp in x_peaks:
            mask = np.abs(xs - xp) < window
            beam_xs = xs[mask]

            if len(beam_xs) < 20:
                beam_centers.append(xp)
                continue

            x_min_local = np.percentile(beam_xs, 5)
            x_max_local = np.percentile(beam_xs, 95)

            beam_centers.append(0.5 * (x_min_local + x_max_local))

        x_peaks = np.array(beam_centers)

        # ==============================
        # Step8：中心线
        # ==============================
        center_x = np.mean(x_peaks)

        center_point_new = np.array([center_x, 0.0])
        center_mean_orig = center_point_new @ R

        dx, dy = dir_y
        x0, y0 = center_mean_orig

        A = dy
        B = -dx
        C = dx * y0 - dy * x0

        # ==============================
        # Step9：可视化（柱状 + 折线）
        # ==============================
        if save_dir is not None:

            o3d.io.write_point_cloud(
                os.path.join(save_dir, f"cluster_main.pcd"),
                pcd
            )

            # o3d.visualization.draw_geometries([pcd])
            
            plt.figure(figsize=(12, 5))

            # 柱状图
            plt.bar(
                bin_centers,
                lengths,
                width=bin_size * 0.9,
                alpha=0.4,
                label="raw length",
                color="skyblue"
            )

            # 折线
            plt.plot(
                bin_centers,
                smooth_lengths,
                label="smoothed length",
                color="red",
                linewidth=2
            )

            # 左右主梁
            for xc in x_peaks:
                plt.axvline(x=xc, color="orange", linestyle="--", linewidth=2)

            # 中心线
            plt.axvline(x=center_x, color="green", linestyle="--", linewidth=2)

            plt.xlabel("X (rotated frame)")
            plt.ylabel("Beam length")
            plt.title("Beam Detection (First Valid Bin Method)")
            plt.legend()
            plt.grid(alpha=0.3)

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "beam_density_bar_line.jpg"), dpi=200)
            plt.close()

            # 主梁线
            beam_lines = []
            y_min_new, y_max_new = ys.min(), ys.max()

            for xp in x_peaks:
                p1_new = np.array([xp, y_min_new])
                p2_new = np.array([xp, y_max_new])

                p1_orig = p1_new @ R
                p2_orig = p2_new @ R

                beam_lines.append((p1_orig, p2_orig))

            self.draw_pcd_direction_image(
                pcd,
                line_eq=[A, B, C],
                extra_lines=beam_lines,
                save_path=os.path.join(save_dir, '2.jpg')
            )

        return {
            "center_line": {
                "point": center_mean_orig,
                "direction": dir_y,
                "equation": [A, B, C]
            },
            "beam_centers_x": x_peaks,
            "rotation_matrix": R,
        }

    def get_truck_direction(self, pcd):

        start_time = time.time()

        direction = [1, 0, 0]
        # ================== 法向估计 ==================
        # 估计点云中每个点的法向量;pcd.estimate_normals()Open3D库中用于估计点云法向量的函数
        # search_param:指定搜索邻域的参数;KDTreeSearchParamHybrid():混合搜索；
        if not pcd.has_normals():
            print("点云没有法线，正在自动计算法线...")
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.normal_radius,
                    max_nn=self.normal_max_nn
                )
            )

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

        dots = np.abs(dots)
        mask = dots >= self.cos_thresh
        match_count = np.sum(mask)
        print(f"点云总数: {len(normals)} | 匹配目标点数: {match_count}")

        side_mask_pcd = pcd.select_by_index(np.where(mask)[0])

        # o3d.visualization.draw_geometries([side_mask_pcd])

        pts_sel = np.asarray(side_mask_pcd.points)
        # ================== 连通分支 ==================
        kdtree = o3d.geometry.KDTreeFlann(side_mask_pcd)
        r = self.connect_radius

        N = len(pts_sel)
        labels = -np.ones(N, int)
        visited = np.zeros(N, bool)

        cid = 0
        for i in range(N):
            if visited[i]: continue
            stack = [i]
            visited[i] = True
            labels[i] = cid
            while stack:
                j = stack.pop()
                _, idxs, _ = kdtree.search_radius_vector_3d(
                    side_mask_pcd.points[j], r
                )
                for k in idxs:
                    if not visited[k]:
                        visited[k] = True
                        labels[k] = cid
                        stack.append(k)
            cid += 1

        # ================== 筛选合法连通区域（YZ 投影面积） ==================
        valid_clusters = []

        for label in np.unique(labels):

            if label == -1:
                continue

            pts_class = pts_sel[labels == label]

            if len(pts_class) < 10:
                continue

            y_min, y_max = pts_class[:, 1].min(), pts_class[:, 1].max()
            z_min, z_max = pts_class[:, 2].min(), pts_class[:, 2].max()

            dy = y_max - y_min
            dz = z_max - z_min

            if dy < 1e-6 or dz < 1e-6:
                continue

            yz_area = dy * dz
            yz_ratio = max(dy / dz, dz / dy)

            if yz_area < self.min_yz_area:
                continue

            if yz_ratio > self.max_yz_proportion:
                continue

            valid_clusters.append((label, pts_class, yz_area))

        # ================== 选择 best_label（用于后续平面 / 底线计算） ==================
        best_label = -1
        best_z = -np.inf

        # valid_clusters: [(label, pts_class, yz_area), ...]
        # pts_class: (N, 3) -> [x, y, z]
        # device_name: 设备名称字符串
        # a: z 方向容许偏差（比如 0.2 / 0.3 / 0.5，按点云尺度来）

        cluster_cor = []
        cluster_label = []

        # 计算每个连通区域的均值
        for label, pts_class, yz_area in valid_clusters:
            mean_x = pts_class[:, 0].mean()
            mean_y = pts_class[:, 1].mean()
            mean_z = pts_class[:, 2].mean()

            cluster_cor.append([mean_z])
            cluster_label.append([label])

        if len(cluster_label) == 0:
            raise RuntimeError("未找到任何合法的连通区域")

        cluster_cor = np.array(cluster_cor)
        cluster_label = np.array(cluster_label)
        max_z = max(cluster_cor)

        for i, (mz, lbl) in enumerate(zip(cluster_cor, cluster_label)):

            if mz == max_z:
                best_label = lbl

        if best_label == -1:
            raise RuntimeError("未找到合法的侧面连通区域")

        # ================== best cluster 点云 ==================
        indices = np.where(labels == best_label)[0]
        side_final_pcd = side_mask_pcd.select_by_index(indices)

        end_time = time.time()

        print(f"Time taken: {end_time - start_time:.2f} seconds")

        # o3d.visualization.draw_geometries([side_final_pcd])
        # normal = self.fit_box_plane_pca(side_final_pcd)
        normal = self.fit_plane(side_final_pcd)

        nx, ny, nz = normal
        dir_vec = np.array([-ny, nx, 0.0])
        return side_final_pcd, dir_vec / np.linalg.norm(dir_vec)