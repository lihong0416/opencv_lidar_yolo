import numpy as np
import open3d as o3d
import os
from typing import Generator, Optional, Tuple


class LvxToPcdConverter:
    """LVX 文件转 PCD 格式的转换器（支持单帧/多帧合并）"""

    def __init__(self, lvx_path: str):
        self.lvx_path = lvx_path
        self._validate_path()

    def _validate_path(self):
        if not os.path.exists(self.lvx_path):
            raise FileNotFoundError(f"文件不存在: {self.lvx_path}")

    def _read_lvx_points(self) -> Generator[np.ndarray, None, None]:
        """
        逐帧读取 LVX 文件中的点云（毫米转米，已应用原始坐标系变换）
        Yields:
            numpy.ndarray: 形状 (N, 3) 的点云数组（单位：米）
        """
        with open(self.lvx_path, 'rb') as rf:
            data = rf.read()
        file_size = len(data)
        idx = 28  # LVX 文件头中的设备数量偏移

        # 读取设备数量及序列号（可忽略）
        device_count = data[idx]
        idx += 1
        serial = data[idx:idx + 16].decode(errors='ignore')
        print(f"设备序列号: {serial}")
        idx += 59 * device_count  # 跳过设备信息块

        while idx < file_size:
            # 获取下一个数据块的起始偏移
            next_offset = int.from_bytes(data[idx + 8:idx + 16], 'little')
            idx += 24  # 跳过帧头
            frame_points = []  # 存储当前帧的所有点

            while idx < next_offset:
                data_type = data[idx + 10]  # 数据类型: 2=点云, 6=陀螺仪
                idx += 19  # 跳过数据包头部
                if data_type == 6:
                    idx += 24  # 跳过陀螺仪数据
                elif data_type == 2:
                    # 解析 96 个点（每个点 14 字节）
                    for _ in range(96):
                        x = int.from_bytes(data[idx:idx + 4], 'little', signed=True)
                        y = -int.from_bytes(data[idx + 4:idx + 8], 'little', signed=True)
                        z = int.from_bytes(data[idx + 8:idx + 12], 'little', signed=True)
                        # reflectivity = data[idx+12]   # 暂不使用反射率
                        # 过滤无效点
                        if x + y + z != 0 and abs(x + y + z) < 1e6:
                            frame_points.append([x, y, z])
                        idx += 14
                else:
                    # 未知类型，跳过
                    print(f"警告：未知数据类型 {data_type}，跳过")
                    break
            # 将毫米转为米并返回当前帧点云
            if frame_points:
                points = np.array(frame_points, dtype=np.float32) / 1000.0
                yield points
            else:
                yield np.empty((0, 3), dtype=np.float32)

    def convert_to_pcd(self, output_dir: str, merge_all: bool = True, frame_interval: int = 1,
                       max_frames: Optional[int] = None):
        """
        将 LVX 文件转换为 PCD 格式

        Args:
            output_dir: 输出目录
            merge_all: True -> 合并所有帧为一个 PCD 文件；False -> 每帧单独保存
            frame_interval: 当 merge_all=False 时，每隔多少帧保存一帧（1 表示每帧都保存）
            max_frames: 最大处理的帧数（None 表示处理全部）
        """
        os.makedirs(output_dir, exist_ok=True)

        if merge_all:
            # 合并所有帧为一个 PCD
            all_points_list = []
            for frame_idx, points in enumerate(self._read_lvx_points()):
                if max_frames and frame_idx >= max_frames:
                    break
                if len(points) > 0:
                    all_points_list.append(points)
                if (frame_idx + 1) % 100 == 0:
                    print(f"已读取 {frame_idx + 1} 帧...")
            if not all_points_list:
                raise RuntimeError("未读取到任何点云数据")
            merged_points = np.vstack(all_points_list)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(merged_points)
            out_path = os.path.join(output_dir, "merged.pcd")
            o3d.io.write_point_cloud(out_path, pcd)
            print(f"合并点云已保存: {out_path} (总点数 {len(merged_points)})")
        else:
            # 逐帧保存
            saved_count = 0
            for frame_idx, points in enumerate(self._read_lvx_points()):
                if max_frames and frame_idx >= max_frames:
                    break
                if len(points) == 0:
                    continue
                if frame_idx % frame_interval == 0:
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(points)
                    out_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.pcd")
                    o3d.io.write_point_cloud(out_path, pcd)
                    saved_count += 1
                    if saved_count % 50 == 0:
                        print(f"已保存 {saved_count} 个 PCD 文件...")
            print(f"共保存 {saved_count} 个 PCD 文件到 {output_dir}")


# 使用示例
if __name__ == "__main__":
    # 请修改为你自己的路径（建议路径中不要包含中文）
    lvx_file = r"D:/zhenjue_pro/dianyun/650/650_L18_6.lvx"  # 确保文件存在且路径无中文
    output_folder = r"D:/zhenjue_pro/dianyun/650/pcd_output"

    converter = LvxToPcdConverter(lvx_file)

    # 方式1：合并所有帧为一个 PCD（推荐用于后续分析）
    converter.convert_to_pcd(output_folder, merge_all=True)

    # 方式2：每 10 帧保存一帧（测试用）
    # converter.convert_to_pcd(output_folder, merge_all=False, frame_interval=10, max_frames=100)