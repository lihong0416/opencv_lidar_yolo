import numpy as np
import open3d as o3d

# # L19
# trans_matrix, y1, y2 = (
#             np.array(
#                 [
#                     [0.82386884,0.01159371,0.56666191,-0.40000000],
#                     [-0.01068931,0.99993078,-0.00491708,0.00000000],
#                     [-0.56667969,-0.00200619,0.82393574,1.28669169],
#                     [0.00000000,0.00000000,0.00000000,1.00000000]
#                 ]
#             ),
#             -0.9,
#             1.0,
#         )
# filepath = "E:\\code_repo\\lvx_convert\\L19\\20.pcd"

# # L18
# trans_matrix, y1, y2 = (
#             np.array(
#                 [
#                     [0.78760308, -0.06629149, 0.61260658, -0.40000000],
#                     [0.09056424, 0.99585286, -0.00867132, 0.00000000],
#                     [-0.60949119, 0.06230980, 0.79034042, 1.27261157],
#                     [0.00000000, 0.00000000, 0.00000000, 1.00000000]
#                 ]
#             ),
#             -1.2,
#             1.0,
#         )

# filepath = "E:\\code_repo\\lvx_convert\\L18\\20.pcd"


# L21
trans_matrix, y1, y2 = (
            np.array(
                    [[0.8154018077318956, 0.019038704531908382, 0.5785822497081149, -0.4], [0.019038704531908382, 0.9980364256778481, -0.05967261306438554, 0.0], [-0.5785822497081149, 0.05967261306438554, 0.8134382334097437, 1.315962716858213], [0.0, 0.0, 0.0, 1.0]]
                ),
            -1.2,
            0.8,
        )

filepath = "E:\\code_repo\\lvx_convert\\L20\\20.pcd"

raw_pcd = o3d.io.read_point_cloud(filepath)

raw_pcd.transform(trans_matrix)
# print(f"Loaded point cloud with {len(pcd.points)} points")

# Step 2: Filter the point cloud in ROI
pcd_rotated_array = np.asarray(raw_pcd.points)
pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 0] < 25.0]
pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 0] > -0.4]
pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 1] < y2]
pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 1] > y1]
pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 2] > 0.0]
pcd_rotated_array = pcd_rotated_array[
    (pcd_rotated_array[:, 0] >= 1.0)
    | (pcd_rotated_array[:, 2] <= 0.2)
]
# print(f"Filtered point cloud contains {len(pcd_rotated_array)} points in ROI.")
pcd_rotated = o3d.geometry.PointCloud()
pcd_rotated.points = o3d.utility.Vector3dVector(pcd_rotated_array)


pcd_filtered = o3d.geometry.PointCloud()
axis_aligned_bounding_box = pcd_filtered.get_axis_aligned_bounding_box()

if len(pcd_rotated_array) > 0:
    # note: z>0.3时可以调整的参数
    pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 2] > 0.3]
    pcd_filtered.points = o3d.utility.Vector3dVector(pcd_rotated_array)
    _, ind = pcd_filtered.remove_radius_outlier(nb_points=10, radius=0.1)
    pcd_filtered.select_by_index(ind)
    x_min = pcd_filtered.get_axis_aligned_bounding_box().get_min_bound()[0]
    pcd_filtered.paint_uniform_color([1.0, 0.2, 0.2])

    axis_aligned_bounding_box = pcd_filtered.get_axis_aligned_bounding_box()
    axis_aligned_bounding_box.color = (1, 0, 0)

    print(f"x_min={x_min}m")

else:
    print(f"len pcd_rotated_array = 0")

coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])

o3d.visualization.draw_geometries([pcd_rotated, pcd_filtered, axis_aligned_bounding_box, coord])

o3d.io.write_point_cloud("./res.pcd", pcd_rotated)