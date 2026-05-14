import math, yaml, time
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt


class SideContainer:
    """车板高度检测估计器"""

    def __init__(self, config_: dict | str):
        """
        初始化估计器
        Args:
            config_: 配置字典，包含以下参数：
                - normal_radius: 法向量估计半径
                - normal_max_nn: 法向量估计最大邻居数
                - x_max: x方向最大值
                - connect_radius: 连通分支半径
                - bottom_height: 底部高度
                - min_yz_area: 最小YZ投影面积
                - max_yz_proportion: 最大YZ比例
                - theta_deg: 角度阈值（度）
        """
        config: dict
        if isinstance(config_, str):
            # 是字符串，作为文件路径加载
            with open(config_, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
        elif isinstance(config_, dict):
            # 已经是字典，直接使用
            config = config_
            pass
        else:
            raise TypeError(f"cfg 必须是文件路径或字典，当前类型: {type(config_)}")

        self.normal_radius = config.get("normal_radius", 0.1)
        self.normal_max_nn = config.get("normal_max_nn", 30)
        self.x_max = config.get("x_max", 5.0)
        self.connect_radius = config.get("connect_radius", 0.1)
        self.bottom_height = config.get("bottom_height", -2.0)
        self.min_yz_area = config.get("min_yz_area", 0.1)
        self.max_yz_proportion = config.get("max_yz_proportion", 10.0)
        self.theta_deg = config.get("theta_deg", 10.0)
        self.cos_thresh = math.cos(math.radians(self.theta_deg))

    def find_xyz_by_yz_scan(self, final_pcd, grid_res=0.01):

        final_pts = np.asarray(final_pcd.points)

        """通过YZ扫描找到箱角点云位置"""
        if final_pts.shape[0] == 0:
            return None

        x_mean = final_pts[:, 0].mean()
        yz = final_pts[:, 1:3]

        y_min, z_min = yz.min(axis=0)
        y_max, z_max = yz.max(axis=0)

        W = int(np.ceil((y_max - y_min) / grid_res)) + 1
        H = int(np.ceil((z_max - z_min) / grid_res)) + 1

        mask = np.zeros((H, W), dtype=np.uint8)

        y_idx = ((yz[:, 0] - y_min) / grid_res).astype(int)
        z_idx = ((yz[:, 1] - z_min) / grid_res).astype(int)

        # 注意：原版没有边界检查，为了保持一致，这里也不添加边界检查
        # 如果出现越界，行为应该与原版一致
        mask[z_idx, y_idx] = 1

        mid = W // 2
        left_cnt = mask[:, :mid].sum()
        right_cnt = mask[:, mid:].sum()

        start_from_left = left_cnt >= right_cnt
        half_width = W / 2

        for zi in range(H):
            row = mask[zi]
            if not row.any():
                continue

            y_indices = np.where(row > 0)[0]
            # 注意：原版没有检查 y_indices 是否为空，为了保持一致，这里也不添加检查
            length = y_indices.max() - y_indices.min()

            if length > half_width:
                # ===== 1. 得到 yz 角点 =====
                z_value = z_min + zi * grid_res + 0.4
                y_value = (y_min + 0.075) if start_from_left else y_max - 0.075
                # ===== 2. 在 yz 平面做局部裁剪 =====
                half_size = 0.10  # ⭐正方形半边长（可调，单位：米）
                mask_local = (
                        (final_pts[:, 1] > y_value - half_size) &
                        (final_pts[:, 1] < y_value + half_size) &
                        (final_pts[:, 2] > z_value - half_size) &
                        (final_pts[:, 2] < z_value + half_size * 2)
                )
                local_pts = final_pts[mask_local]
                # ===== 3. 计算局部 x =====
                if local_pts.shape[0] > 10:  # 防止点太少
                    x_value = local_pts[:, 0].mean()
                else:
                    # fallback（避免空）
                    x_value = final_pts[:, 0].mean()
                return np.array([x_value, y_value, z_value])

        return None

    def estimate(
            self,
            pcd,
            name: str = "8"
    ):

        # start_time = time.time()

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

        pts_sel = np.asarray(side_mask_pcd.points)

        # ================== 连通分支 ==================
        # kdtree = o3d.geometry.KDTreeFlann(side_mask_pcd)
        r = self.connect_radius

        # N = len(pts_sel)
        # labels = -np.ones(N, int)
        # visited = np.zeros(N, bool)

        cid = 0

        labels = np.array(
            side_mask_pcd.cluster_dbscan(eps=r, min_points=5)
        )

        # max_label = labels.max()
        # colors = plt.get_cmap("tab20")(labels / (max_label if max_label > 0 else 1))
        # colors[labels < 0] = [0, 0, 0, 1]  # Black for noise points (-1)
        # side_mask_pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])


        # o3d.io.write_point_cloud("test.pcd", side_mask_pcd)
        # o3d.visualization.draw_geometries([side_mask_pcd])

        # ================== 筛选合法连通区域（YZ 投影面积） ==================
        valid_clusters = []  # [(label, pts_class, yz_area)]

        for label in np.unique(labels):

            if label == -1:
                continue

            mask = (labels == label)
            pts_class = pts_sel[mask]

            if len(pts_class) < 10:
                continue


            xs = pts_class[:, 0]
            ys = pts_class[:, 1]
            zs = pts_class[:, 2]

            # 计算 YZ 平面投影面积
            y_min, y_max = ys.min(), ys.max()
            z_min, z_max = zs.min(), zs.max()
            yz_area = (y_max - y_min) * (z_max - z_min)
            # 注意：原版没有除零检查，为了保持一致，这里也不添加检查（如果出现除零会报错，行为与原版一致）
            yz_proportion = max((y_max - y_min) / (z_max - z_min), (z_max - z_min) / (y_max - y_min))


            if yz_area < self.min_yz_area:
                continue

            if yz_proportion > self.max_yz_proportion:
                continue

            valid_clusters.append((label, pts_class, yz_area))

        # ================== 选择 best_label（用于后续平面 / 底线计算） ==================
        best_label = -1

        cluster_stats = []
        distance_z = 0.2

        # 计算每个连通区域的均值
        for label, pts_class, yz_area in valid_clusters:
            mean_x = pts_class[:, 0].mean()
            mean_y = pts_class[:, 1].mean()
            mean_z = pts_class[:, 2].mean()

            cluster_stats.append([mean_x, mean_y, mean_z, label])

        if len(cluster_stats) == 0:
            raise RuntimeError("未找到任何合法的连通区域")

        cluster_stats = np.array(cluster_stats)  # shape: (K, 4)

        # 先根据 max(mean_z) 找 best_label
        best_idx = np.argmax(cluster_stats[:, 2])
        best_mean_x, best_mean_y, best_mean_z, candidate_label = cluster_stats[best_idx]

        # 在其余连通区域中找 z 相邻的
        neighbor_candidates = []

        for i, (mx, my, mz, lbl) in enumerate(cluster_stats):
            if lbl == candidate_label:
                continue
            if abs(mz - best_mean_z) <= distance_z:
                neighbor_candidates.append([mx, my, mz, lbl])

        # 根据是否找到"另一侧"
        if len(neighbor_candidates) == 0:
            # ✅ 只有一个侧面
            best_label = int(candidate_label)

        elif len(neighbor_candidates) == 1:
            # 正常左右两侧
            nb_mean_x, nb_mean_y, nb_mean_z, nb_label = neighbor_candidates[0]

            # 根据 device 判断取左还是右
            # 这里假设：x 越小越左，x 越大越右
            if name in ["6", "7"]:
                best_label = int(candidate_label if best_mean_x < nb_mean_x else nb_label)
            elif name in ["8", "9"]:
                best_label = int(candidate_label if best_mean_x > nb_mean_x else nb_label)
            else:
                # 默认策略：保留 mean_z 最大的
                best_label = int(candidate_label)

        else:
            # 理论上不该出现，防御式处理
            # 取 mean_x 最极端的一个
            neighbor_candidates = np.array(neighbor_candidates)
            if name in ["8", "9"]:
                idx = np.argmin(neighbor_candidates[:, 0])
            else:
                idx = np.argmax(neighbor_candidates[:, 0])
            best_label = int(neighbor_candidates[idx, 3])

        if best_label == -1:
            raise RuntimeError("未找到合法的侧面连通区域")

        # ================== best cluster 点云 ==================
        # final_pts = pts_sel[labels == best_label]

        selected_indices = np.where(labels == best_label)[0]
        final_pcd = side_mask_pcd.select_by_index(selected_indices)

        # ================== 箱角点云大致位置(x,y,z) ==================
        xyz = self.find_xyz_by_yz_scan(final_pcd)

        return 0.0, xyz, final_pcd
