import numpy as np
import open3d as o3d
# from livox_interfaces.msg import CustomMsg
# from livox_interfaces.msg import CustomPoint
from sensor_msgs.msg import PointCloud2, PointField


# def custom_to_ndarray(msg: CustomMsg):
#     points: list[CustomPoint] = msg.points
#     return np.asarray([[p.x, p.y, p.z] for p in points], dtype=np.float32)


# def custom_to_pcd(msg: CustomMsg):
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(custom_to_ndarray(msg))
#     return pcd


field_dtype_map = {
    PointField.INT8: np.int8,
    PointField.UINT8: np.uint8,
    PointField.INT16: np.int16,
    PointField.UINT16: np.uint16,
    PointField.INT32: np.int32,
    PointField.UINT32: np.uint32,
    PointField.FLOAT32: np.float32,
    PointField.FLOAT64: np.float64,
}


def pc2_to_ndarray(msg: PointCloud2):
    # 每个点在 data 中占用的字节数
    step = msg.point_step
    n = msg.height * msg.width

    # 构建结构化 dtype：包含 x, y, z 三个字段
    offsets, formats = [], []
    for name in ("x", "y", "z"):
        field = next(f for f in msg.fields if f.name == name)
        offsets.append(field.offset)
        formats.append(field_dtype_map[field.datatype])

    dtype = np.dtype(
        {
            "names": ("x", "y", "z"),
            "formats": formats,
            "offsets": offsets,
            "itemsize": step,  # 整个点占多少字节
        }
    )

    # 直接一次性把 data 整块解析为结构化数组
    data = np.frombuffer(msg.data, dtype=dtype, count=n)
    arr = np.column_stack((data["x"], data["y"], data["z"]))
    return arr.astype(np.float32, copy=False)


def pc2_to_pcd(msg: PointCloud2):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc2_to_ndarray(msg))
    return pcd
