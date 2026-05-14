
import time
import numpy as np
from multiprocessing import Queue
from py_common_package.shared_memory_pool import SharedMemoryPool
from rtg_common_package.base.process_base import (
    AlglProcessBase,
    AlglProcessIOHelper,
    AlglProcessContext,
)

# ---------------------------------------------------------------------------
# 一. 定义一个简单的算法进程子类
# ---------------------------------------------------------------------------

class DummyProcess(AlglProcessBase[np.ndarray, dict]):
    def load_model(self):
        # 模型加载逻辑（这里简单模拟）
        print(f"[Worker-{self.process_id}] Dummy model loaded.")

    def do_run(self, data, frame, context, id):
        """这里模拟算法处理"""
        if frame is not None:
            mean_val = float(frame.mean())
            print(f"[Worker-{self.process_id}] {id}: frame_mean={mean_val}, data={data}")
            return {"mean": mean_val, "payload": data, "id": id}
        else:
            return {"mean": None, "payload": data, "id": id}


# ---------------------------------------------------------------------------
# 二. 测试逻辑主体
# ---------------------------------------------------------------------------

def test_algl_process_shared_memory():
    # 初始化通信对象
    input_q = {"cam": Queue()}
    output_q = {"cam": Queue()}
    shm_pools = {"cam": SharedMemoryPool("cam_test", (2160, 3840, 3), np.uint8)}

    # 构建 context 并启动子进程
    context = AlglProcessContext(
        input_queue_dict=input_q,
        output_queue_dict=output_q,
        shm_pools=shm_pools,
        process_id="0",
    )

    worker = DummyProcess(context)
    worker.start()

    # 创建主进程 I/O 辅助器
    io_helper = AlglProcessIOHelper(input_q, shm_pools)

    # 模拟推送 10 帧任务
    for i in range(10):
        frame = np.full((2160, 3840, 3), i, np.uint8)
        io_helper.put_input(frame=frame, payload=f"frame-{i}", id="cam")
        time.sleep(0.05)

    # 检查输出结果
    for _ in range(10):
        if not output_q["cam"].empty():
            result = output_q["cam"].get()
            print("[Main] Got result:", result)

    # 停止子进程
    worker.terminate()
    worker.join()
    shm_pools["cam"].close()
    print("✅ 测试结束")


if __name__ == "__main__":
    test_algl_process_shared_memory()
