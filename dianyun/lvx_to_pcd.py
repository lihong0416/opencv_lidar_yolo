# -*- coding: utf-8 -*-
import os
import numpy as np
import open3d as o3d


# =========================================================
# 直接在这里改路径
# =========================================================
LVX_PATH = r"D:\zhenjue\测距\651轮吊标定\651-L20_6排.lvx"

OUT_PCD_PATH = r"D:\zhenjue_pro\dianyun\output\651_L20_6.pcd"

# 是否对 Y 轴取反
# 你原来的代码是 B2D_Y = 0 - 原始Y，所以这里默认 True
Y_REVERSE = True

# 异常点过滤阈值，单位 mm
# 一般不用改
MAX_ABS_SUM_MM = 1e8


def lvx_to_single_pcd(
    lvx_path: str,
    save_pcd_path: str,
    y_reverse: bool = True,
    max_abs_sum_mm: float = 1e8,
):
    """
    单个 LVX 文件转换成单个 PCD 文件。
    """

    if not os.path.isfile(lvx_path):
        raise FileNotFoundError(f"LVX 文件不存在: {lvx_path}")

    out_dir = os.path.dirname(save_pcd_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(lvx_path, "rb") as rf:
        data = rf.read()

    fsize = len(data)

    if fsize < 100:
        raise RuntimeError(f"LVX 文件太小，可能不是有效文件: {lvx_path}")

    idx = 28

    device_count = data[idx]
    idx += 1

    try:
        lidar_sn = data[idx:idx + 16].decode(errors="ignore").strip("\x00")
    except Exception:
        lidar_sn = "unknown"

    print(f"LidarSN: {lidar_sn}")
    print(f"DeviceCount: {device_count}")

    # 跳过设备信息区
    idx = idx + 59 * device_count

    all_points = []
    frame_count = 0
    packet_count = 0
    point_count = 0

    while idx < fsize:
        # 每一帧 frame header 至少需要 24 字节
        if idx + 24 > fsize:
            break

        # 下一帧位置
        next_frame_idx = int.from_bytes(data[idx + 8:idx + 16], "little")

        # 防止异常 next_frame_idx 导致死循环
        if next_frame_idx <= idx or next_frame_idx > fsize:
            print(f"[WARN] 异常 next_frame_idx={next_frame_idx}, 当前 idx={idx}, 停止解析")
            break

        idx += 24
        frame_count += 1

        while idx < next_frame_idx:
            # 每个 packet header 至少 19 字节
            if idx + 19 > fsize:
                idx = next_frame_idx
                break

            dtype = data[idx + 10]
            idx += 19
            packet_count += 1

            if dtype == 6:
                # IMU / gyro 数据，跳过 24 字节
                if idx + 24 > fsize:
                    idx = next_frame_idx
                    break
                idx += 24

            elif dtype == 2:
                # Cartesian point cloud
                # 每包 96 个点，每点 14 字节
                for _ in range(96):
                    if idx + 14 > fsize or idx + 14 > next_frame_idx:
                        idx = next_frame_idx
                        break

                    x_mm = int.from_bytes(data[idx:idx + 4], "little", signed=True)
                    y_mm_raw = int.from_bytes(data[idx + 4:idx + 8], "little", signed=True)
                    z_mm = int.from_bytes(data[idx + 8:idx + 12], "little", signed=True)

                    y_mm = -y_mm_raw if y_reverse else y_mm_raw

                    # 过滤全 0 点和明显异常点
                    if not (x_mm == 0 and y_mm == 0 and z_mm == 0):
                        if abs(x_mm) + abs(y_mm) + abs(z_mm) < max_abs_sum_mm:
                            all_points.append([
                                x_mm / 1000.0,
                                y_mm / 1000.0,
                                z_mm / 1000.0
                            ])
                            point_count += 1

                    idx += 14

            else:
                # 遇到未知 dtype，跳到下一帧，避免错位死循环
                print(f"[WARN] 未支持 dtype={dtype}, frame={frame_count}, 跳到下一帧")
                idx = next_frame_idx
                break

        idx = next_frame_idx

    if len(all_points) == 0:
        raise RuntimeError("没有解析到有效点云，请检查 LVX 文件或 dtype 是否不是 2")

    points = np.asarray(all_points, dtype=np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    ok = o3d.io.write_point_cloud(save_pcd_path, pcd)

    if not ok:
        raise RuntimeError(f"PCD 保存失败: {save_pcd_path}")

    print("=" * 80)
    print("LVX 转 PCD 完成")
    print(f"输入 LVX: {lvx_path}")
    print(f"输出 PCD: {save_pcd_path}")
    print(f"帧数 frame_count: {frame_count}")
    print(f"包数 packet_count: {packet_count}")
    print(f"点数 point_count: {point_count}")
    print("=" * 80)


if __name__ == "__main__":
    lvx_to_single_pcd(
        lvx_path=LVX_PATH,
        save_pcd_path=OUT_PCD_PATH,
        y_reverse=Y_REVERSE,
        max_abs_sum_mm=MAX_ABS_SUM_MM,
    )