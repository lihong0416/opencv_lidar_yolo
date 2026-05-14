import numpy as np
import open3d as o3d
import copy

class FixedGroundCalibrator:
    def __init__(self):
        self.raw_pcd = None
        self.ground_pcd = None
        self.ground_plane = None
        self.T_final = np.eye(4)
        
    def load_pcd(self, filepath):
        """加载PCD文件"""
        self.raw_pcd = o3d.io.read_point_cloud(filepath)
        return self.raw_pcd
    
    def detect_ground_plane(self, distance_threshold=0.05):
        """检测地面平面"""

        # 去除离群点
        cl, ind = self.raw_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        pcd_clean = self.raw_pcd.select_by_index(ind)
        
        # RANSAC平面检测
        plane_model, inliers = pcd_clean.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=20,
            num_iterations=1000
        )
        
        # 归一化平面方程
        a, b, c, d = plane_model
        norm = np.sqrt(a*a + b*b + c*c)
        a, b, c, d = a/norm, b/norm, c/norm, d/norm
        
        self.ground_plane = (a, b, c, d)
        self.ground_pcd = pcd_clean.select_by_index(inliers)
        
        print(f"地面平面方程: {a:.6f}x + {b:.6f}y + {c:.6f}z + {d:.6f} = 0")

        return self.ground_plane, inliers
    
    def compute_ground_to_z0_transform(self):
        """
        计算将地面校准到z=0的变换矩阵
        关键：确保地面在变换后确实在z=0平面
        """
        a, b, c, d = self.ground_plane
        
        # 1. 计算地面法向量
        ground_normal = np.array([a, b, c])
        
        # 2. 计算旋转矩阵：使地面法向量与Z轴对齐
        target_z = np.array([0, 0, 1])
        
        # 使用罗德里格斯公式计算旋转
        v = np.cross(ground_normal, target_z)
        s = np.linalg.norm(v)
        c_val = np.dot(ground_normal, target_z)
        
        if s < 1e-6:
            if c_val > 0:
                R = np.eye(3)
            else:
                R = -np.eye(3)
        else:
            vx = np.array([
                [0, -v[2], v[1]],
                [v[2], 0, -v[0]],
                [-v[1], v[0], 0]
            ])
            R = np.eye(3) + vx + vx @ vx * ((1 - c_val) / (s ** 2))
        
        # 3. 关键：计算正确的平移向量
        # 方法1：计算地面点的平均高度，然后将地面平移到z=0
        if self.ground_pcd and len(self.ground_pcd.points) > 0:
            ground_points = np.asarray(self.ground_pcd.points)
            
            # 先应用旋转，然后计算需要多少平移来使地面到z=0
            ground_points_rotated = (R @ ground_points.T).T
            
            # 计算旋转后地面点的平均z值
            mean_z = np.mean(ground_points_rotated[:, 2])
            
            # 需要的平移：将平均z值移动到0
            t = np.array([0, 0, -mean_z])
            
            print(f"旋转后地面平均高度: {mean_z:.6f}")
            print(f"需要的Z轴平移: {-mean_z:.6f}")
        
        # 方法2：使用平面方程直接计算
        else:
            # 对于平面ax+by+cz+d=0，点(x,y,z)到平面的带符号距离为(ax+by+cz+d)/sqrt(a^2+b^2+c^2)
            # 原点(0,0,0)到平面的距离为d（因为法向量已归一化）
            distance = d  # 注意：这里d是平面方程的常数项
            
            # 计算将原点投影到平面上的点
            projected_point = -distance * ground_normal
            
            # 我们需要将这个点平移到原点
            t = -projected_point
            
            print(f"原点到平面距离: {distance:.6f}")
            print(f"原点投影点: {projected_point}")
            print(f"需要的平移: {t}")
        
        # 4. 构建变换矩阵（先旋转后平移）
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        
        # 5. 验证：应用变换到地面点，检查z值
        if self.ground_pcd:
            ground_transformed = copy.deepcopy(self.ground_pcd)
            ground_transformed.transform(T)
            ground_points_t = np.asarray(ground_transformed.points)
            
            mean_z_t = np.mean(ground_points_t[:, 2])
            std_z_t = np.std(ground_points_t[:, 2])
            
            print(f"\n验证地面校准:")
            print(f"  变换后地面平均高度: {mean_z_t:.6f}")
            print(f"  变换后地面高度标准差: {std_z_t:.6f}")
            
            if abs(mean_z_t) < 0.01 and std_z_t < 0.05:
                print("  ✓ 地面校准成功!")
            else:
                print("  ⚠ 地面校准可能不准确")
        
        return T, R, t
    
    def apply_radar_orientation(self, T_ground, radar_yaw_deg=0, x_offset=-0.4, y_offset=0.0, z_offset=0.0):
        """
        应用雷达朝向调整 radar_yaw_deg  目标车道线朝向 -> 当前朝向角度, 通常为0
        确保雷达主要朝向与X轴对齐 x_offset 当前雷达坐标原点 - 目标雷达坐标原点
        y_offset  当前雷达坐标原点 - 目标雷达坐标原点
        """
        # 1. 应用地面校准
        pcd_ground = copy.deepcopy(self.raw_pcd)
        pcd_ground.transform(T_ground)
        
        # # 2. 提取非地面点（可能包含前景物体）
        # all_points = np.asarray(pcd_ground.points) # 提取视野中心的方向
        # all_points = all_points[all_points[:, 1] < 0.2]
        # all_points = all_points[all_points[:, 1] > -0.2]
        # # 3. 使用PCA找到主要水平方向
        # # 只考虑x,y坐标，忽略z
        # xy_points = all_points[:, :2]
        # xy_centered = -xy_points + np.mean(xy_points, axis=0)
        
        # # 计算协方差矩阵
        # cov_matrix = np.cov(xy_centered.T)
        # eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # # 按特征值排序（从大到小）
        # sorted_indices = np.argsort(eigenvalues)[::-1]
        # eigenvectors = eigenvectors[:, sorted_indices]
        
        # # 第一个特征向量是主要方向
        # main_direction = eigenvectors[:, 0]
        
        # # 4. 计算旋转角度（使主要方向与X轴对齐）
        # x_axis = np.array([-1, 0])
        # dot_product = np.dot(main_direction, x_axis)
        # det = np.linalg.det([main_direction, x_axis])
        # angle = np.arctan2(det, dot_product)

        angle = 0.0
        # 添加用户指定的偏航角
        total_angle = angle + np.radians(radar_yaw_deg)
        
        # 5. 创建旋转矩阵（绕Z轴）
        R_yaw = np.array([
            [np.cos(total_angle), -np.sin(total_angle), 0],
            [np.sin(total_angle), np.cos(total_angle), 0],
            [0, 0, 1]
        ])
        
        # 6. 计算旋转后的平移（保持地面在z=0）
        # 获取当前变换的平移部分
        t_ground = T_ground[:3, 3]
        
        # 应用旋转到平移向量
        t_rotated = R_yaw @ t_ground

        t_rotated[0] += x_offset 
        t_rotated[1] += y_offset 
        t_rotated[2] += z_offset 

        # 7. 构建朝向调整矩阵
        T_orientation = np.eye(4)
        T_orientation[:3, :3] = R_yaw
        T_orientation[:3, 3] = t_rotated - t_ground
        
        # 8. 组合变换：先朝向调整，再地面校准
        T_final = T_orientation @ T_ground
        
        print(f"\n朝向调整:")
        # print(f"  检测到的主要方向: [{main_direction[0]:.3f}, {main_direction[1]:.3f}]")
        print(f"  自动旋转角度: {np.degrees(angle):.2f}°")
        print(f"  总旋转角度: {np.degrees(total_angle):.2f}°")
        
        return T_final, T_orientation, total_angle
    
    def calibrate_ground_to_z0(self, radar_yaw_deg=0, x_offset=-0.4, y_offset=0.0, z_offset=0.0, visualize=True):
        """完整的地面校准流程"""
        
        # 1. 检测地面
        self.detect_ground_plane()
        
        # 2. 计算地面到z=0的变换
        T_ground, R_ground, t_ground = self.compute_ground_to_z0_transform()
        
        print(f"\n地面校准矩阵:")
        print(T_ground)
        
        # 3. 应用雷达朝向
        T_final, T_orientation, yaw_angle = self.apply_radar_orientation(
            T_ground, radar_yaw_deg, x_offset, y_offset, z_offset
        )
        
        self.T_final = T_final
        
        # 4. 验证最终结果
        self.verify_final_calibration()
        
        # 5. 可视化
        if visualize:
            self.visualize_calibration_results()
        
        return T_final
    
    def verify_final_calibration(self):
        """验证最终校准结果"""
        print("\n" + "=" * 60)
        print("最终校准验证")
        print("=" * 60)
        
        # 应用最终变换到地面点
        if self.ground_pcd:
            ground_transformed = copy.deepcopy(self.ground_pcd)
            ground_transformed.transform(self.T_final)
            ground_points = np.asarray(ground_transformed.points)
            
            # 统计地面点高度
            z_values = ground_points[:, 2]
            
            print("地面点高度统计:")
            print(f"  点数: {len(z_values)}")
            print(f"  平均值: {np.mean(z_values):.6f} m")
            print(f"  标准差: {np.std(z_values):.6f} m")
            print(f"  最小值: {np.min(z_values):.6f} m")
            print(f"  最大值: {np.max(z_values):.6f} m")
            print(f"  中位数: {np.median(z_values):.6f} m")
            
            # 检查统计特性显示最终校准后（蓝色）...
            mean_abs = abs(np.mean(z_values))
            std_z = np.std(z_values)
            
            print(f"\n校准质量评估:")
            if mean_abs < 0.001 and std_z < 0.01:
                print("  ✓ 优秀: 地面非常平整且在z=0")
            elif mean_abs < 0.01 and std_z < 0.05:
                print("  ✓ 良好: 地面基本水平")
            elif mean_abs < 0.05 and std_z < 0.1:
                print("  ⚠ 一般: 地面有一定倾斜或起伏")
            else:
                print("  ✗ 较差: 地面校准不准确")
            
            # 直方图分析
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 4))
            
            plt.subplot(1, 2, 1)
            plt.hist(z_values, bins=50, alpha=0.7, color='blue', edgecolor='black')
            plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='z=0')
            plt.xlabel('height (m)')
            plt.ylabel('point nums')
            plt.title('ground points')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.subplot(1, 2, 2)
            plt.scatter(range(len(z_values)), z_values, s=1, alpha=0.5)
            plt.axhline(y=0, color='red', linestyle='--', linewidth=2, label='z=0')
            plt.xlabel('point index')
            plt.ylabel('height (m)')
            plt.title('groud points')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        # 检查整个点云
        pcd_transformed = copy.deepcopy(self.raw_pcd)
        pcd_transformed.transform(self.T_final)
        all_points = np.asarray(pcd_transformed.points)
        
        print(f"\n整个点云高度统计:")
        print(f"  总点数: {len(all_points)}")
        print(f"  Z轴范围: [{np.min(all_points[:, 2]):.3f}, {np.max(all_points[:, 2]):.3f}]")
        print(f"  Z轴平均值: {np.mean(all_points[:, 2]):.3f}")
        
        # 计算地面点占比
        if self.ground_pcd:
            ground_ratio = len(self.ground_pcd.points) / len(self.raw_pcd.points)
            print(f"  地面点占比: {ground_ratio*100:.1f}%")
    
    def visualize_calibration_results(self):
        """可视化校准结果"""
        print("\n可视化校准结果...")
        
        # 创建三个版本的几何体
        pcd_raw = self.raw_pcd
        pcd_ground = copy.deepcopy(self.raw_pcd)
        
        # 计算中间变换（只做地面校准，不做朝向调整）
        T_ground, _, _ = self.compute_ground_to_z0_transform()
        
        pcd_ground.transform(T_ground)
        
        pcd_final = copy.deepcopy(self.raw_pcd)
        pcd_final.transform(self.T_final)
        print('=====\n', repr(self.T_final.tolist()), '=====\n')

        # 设置颜色
        pcd_raw.paint_uniform_color([0.7, 0.7, 0.7])      # 灰色：原始
        pcd_ground.paint_uniform_color([0.2, 0.8, 0.2])  # 绿色：地面校准
        pcd_final.paint_uniform_color([0.2, 0.2, 0.8])   # 蓝色：最终
        
        # 创建坐标轴
        coord_size = 1.0
        coord_raw = o3d.geometry.TriangleMesh.create_coordinate_frame(size=coord_size)
        coord_ground = copy.deepcopy(coord_raw)
        coord_final = copy.deepcopy(coord_raw)
        
        coord_ground.transform(T_ground)
        coord_final.transform(self.T_final)
        
        # 创建XY平面网格（z=0）
        grid = self.create_xy_grid(size=5.0, resolution=0.5)
        
        print("\n1. 显示原始点云...")
        o3d.visualization.draw_geometries(
            [pcd_raw, coord_raw],
            window_name="1. 原始点云",
            width=800, height=600
        )
        
        # print("\n2. 显示地面校准后（绿色）...")
        # o3d.visualization.draw_geometries(
        #     [pcd_ground, coord_ground, grid],
        #     window_name="2. 地面校准后 (应与网格平面重合)",
        #     width=800, height=600
        # )
        
        # print("\n3. 显示最终校准后（蓝色）...")
        # o3d.visualization.draw_geometries(
        #     [pcd_final, coord_final, grid],
        #     window_name="3. 最终校准后",
        #     width=800, height=600
        # )
        
        # 对比可视化
        print("\n4. 对比所有阶段...")
        # 创建半透明的网格
        grid_transparent = self.create_xy_grid(size=5.0, resolution=0.5)
        grid_transparent.paint_uniform_color([1, 1, 1])
        
        o3d.visualization.draw_geometries(
            [pcd_raw, coord_raw, 
             pcd_ground, coord_ground,
             grid_transparent],
            window_name="校准过程对比",
            width=1000, height=800
        )
        
        # 地面点特写
        if self.ground_pcd:
            print("\n5. 地面点特写...")
            ground_final = copy.deepcopy(self.ground_pcd)
            ground_final.transform(self.T_final)
            ground_final.paint_uniform_color([1, 0.5, 0])  # 橙色
            
            # 放大视图
            vis = o3d.visualization.Visualizer()
            vis.create_window(window_name="地面点特写", width=800, height=600)
            
            vis.add_geometry(ground_final)
            vis.add_geometry(grid)
            
            # 添加坐标轴（小一点）
            coord_small = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
            vis.add_geometry(coord_small)
            
            # 设置视角只看地面附近
            ctr = vis.get_view_control()
            ctr.set_zoom(0.5)
            ctr.set_lookat([0, 0, 0])
            ctr.set_front([0, -1, 0.3])
            ctr.set_up([0, 0, 1])
            
            vis.run()
            vis.destroy_window()
    
    def create_xy_grid(self, size=5.0, resolution=0.5):
        """创建XY平面网格（z=0）"""
        lines = []
        colors = []
        
        # X方向线条
        for y in np.arange(-size, size + resolution, resolution):
            lines.append([-size, y, 0])
            lines.append([size, y, 0])
            colors.append([0.8, 0.8, 0.8])
            colors.append([0.8, 0.8, 0.8])
        
        # Y方向线条
        for x in np.arange(-size, size + resolution, resolution):
            lines.append([x, -size, 0])
            lines.append([x, size, 0])
            colors.append([0.8, 0.8, 0.8])
            colors.append([0.8, 0.8, 0.8])
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(lines)
        line_set.lines = o3d.utility.Vector2iVector(
            [[i, i+1] for i in range(0, len(lines), 2)]
        )
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
    
    def save_results(self, output_dir="calibration_results"):
        """保存校准结果"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存变换后的点云
        pcd_calibrated = copy.deepcopy(self.raw_pcd)
        pcd_calibrated.transform(self.T_final)
        o3d.io.write_point_cloud(f"{output_dir}/calibrated.pcd", pcd_calibrated)
        
        # 保存变换矩阵
        np.savetxt(f"{output_dir}/T_final.txt", self.T_final, header="[", footer="]", fmt='%.8f', delimiter=',')
        
        # 保存地面点
        if self.ground_pcd:
            ground_calibrated = copy.deepcopy(self.ground_pcd)
            ground_calibrated.transform(self.T_final)
            o3d.io.write_point_cloud(f"{output_dir}/ground_points.pcd", ground_calibrated)
        
        print(f"\n结果已保存到 {output_dir}/ 目录")
        
        return pcd_calibrated


def test_ground_calibration():
    """测试地面校准"""
    
    # 创建校准器
    calibrator = FixedGroundCalibrator()
    
    # 1. 加载点云或创建示例数据
    pcd_file = "E:\\code_repo\\lvx_convert\\L20\\20.pcd"
    
    calibrator.load_pcd(pcd_file)
    
    # 应用雷达朝向调整 radar_yaw_deg  目标车道线朝向 -> 当前朝向角度, 通常为0
    # 确保雷达主要朝向与X轴对齐 x_offset 当前雷达坐标原点 - 目标雷达坐标原点
    # y_offset  当前雷达坐标原点 - 目标雷达坐标原点
    # 2. 运行校准（可指定雷达朝向角度）
    T_final = calibrator.calibrate_ground_to_z0(
        radar_yaw_deg=0.0,  # 可选：调整雷达朝向角度 deg
        x_offset=-0.4,
        y_offset=0.0,
        z_offset=-0.00,
        visualize=True, 
    )
    
    # 3. 保存结果
    calibrator.save_results()
    
    return calibrator

# 运行测试
if __name__ == "__main__":
    # 单个文件测试
    print("开始地面校准测试...")
    calibrator = test_ground_calibration()
    
