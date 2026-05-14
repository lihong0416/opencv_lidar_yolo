import multiprocessing as mp
import time
from py_common_package.shared_memory_pool import SharedMemoryPool
import numpy as np


def producer_task(pool: SharedMemoryPool):
    try:
        for i in range(100):
            frame = np.full(pool.shape, i * 10, np.int32)
            pool.write_frame(frame)
            print(f"[Producer] 写入帧 {i}")
            time.sleep(0.04)
    except Exception as e:
        import traceback

        print("\n[Consumer] 异常发生！\n")
        traceback.print_exc()


def consumer_task(pool: SharedMemoryPool):
    try:
        while True:
            arr, shm = pool.get_latest_frame()
            if arr is not None:
                print(f"[Consumer] 读取均值={arr.mean():.1f}")
                if shm:
                    shm.close()
            else:
                print("[Consumer] 无新帧")
            time.sleep(0.1)
    except Exception as e:
        import traceback

        print("\n[Consumer] 异常发生！\n")
        traceback.print_exc()


if __name__ == "__main__":

    shape = (2160, 3840, 3)
    pool = SharedMemoryPool("camera", shape, np.int32)

    p = mp.Process(target=producer_task, args=(pool,))
    c = mp.Process(target=consumer_task, args=(pool,))
    p.start()
    c.start()
    p.join()
    c.join()

    pool.close()
