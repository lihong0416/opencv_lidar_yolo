import numpy as np
import open3d as o3d
import os
from collections import deque


class lvx_pcd:
    def __init__(self, ):
        pass

    def process_file(self, file_name: str, frame_num: int, save_dir):
        Idx = 28
        rf = open(file_name, 'rb')
        d = rf.read()
        FSIZE = len(d)
        DeviceCount = d[Idx]
        Idx += 1
        print("LidarSN", d[Idx:Idx+16].decode())
        
        self.points_queue = deque(maxlen=frame_num)

        Idx = Idx + 59 * DeviceCount
        list1 = []

        end = 0
        b = 0
        while (Idx < FSIZE):

            nxt = int.from_bytes(d[Idx+8:(Idx+16)], 'little')

            Idx = Idx + 24
            b = b+1
            while Idx < nxt:
                dtype = d[Idx+10]
                Idx = Idx + 19

                if dtype == 6:
                    # The data is gyro outputs. Please modify here if you want to use that data.
                    Idx = Idx + 24
                elif dtype == 2:
                    # Data is point clouds.
                    for i in range(96):

                        B2D_X = int.from_bytes(d[Idx:Idx+4], 'little', signed=True)
                        B2D_Y = 0 - \
                            int.from_bytes(d[Idx+4:Idx+8], 'little', signed=True)
                        B2D_Z = int.from_bytes(
                            d[Idx+8:Idx+12], 'little', signed=True)
                        list_tmp = ([B2D_X,
                                    B2D_Y,
                                    B2D_Z,
                                    d[Idx+12]
                                    ])
                        if not B2D_X+B2D_Y+B2D_Z == 0 and B2D_X+B2D_Y+B2D_Z < 1e6:
                            list1.append(list_tmp)
                        Idx = Idx + 14
                else:
                    # Something is wrong..
                    print("dtype", dtype)

            OutData = np.array(list1)
            list1 = []
            OutData = np.delete(OutData, 3, 1)
            OutData = OutData/1000
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(OutData)
            self.points_queue.append(pcd)

            if (b % frame_num == 0 ):
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                all_points = np.vstack([np.asarray(pcd.points) for pcd in self.points_queue])
                merged = o3d.geometry.PointCloud()
                merged.points = o3d.utility.Vector3dVector(all_points)
                o3d.io.write_point_cloud(save_dir + str(b) + '.pcd', merged)
        rf.close
                

if __name__ == "__main__":
    convector = lvx_pcd()
    file_path = r"D:\zhenjue_pro\dianyun\650轮吊标定\650_L18_6排.lvx"
    convector.process_file(file_path, 20, "D:\\zhenjue_pro\\dianyun\\650轮吊标定")