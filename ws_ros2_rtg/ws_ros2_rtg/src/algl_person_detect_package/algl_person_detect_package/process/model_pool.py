import asyncio
from pyexpat import model
import queue

from typing import Any, Callable

class ModelPool:
    def __init__(self, pool_size: int = 2):
        """
        初始化模型池
        :param pool_size: 模型实例数量（建议≤CPU核心数，避免资源过载）
        """
        self.pool = queue.Queue(maxsize=pool_size)

    def get_model(self) -> Any:
        """从池里获取一个模型实例（阻塞等待）"""
        return self.pool.get()

    def release_model(self, model) -> None:
        """归还模型到池里"""
        self.pool.put(model)

def sync_process(model) -> Any:
    """同步推理函数（推理本身是同步的，用线程包装）"""
    # 在这里调用模型的推理方法
    result = model.infer()
    return result
    
async def async_process():
    """异步处理函数，从模型池获取模型进行推理"""
    model = await asyncio.to_thread(model_pool.get_model)
    try:
        # 使用模型进行推理处理
        result = await asyncio.to_thread(sync_process, model)
        return result
    finally:
        await asyncio.to_thread(model_pool.release_model, model)
            
async def async_process_loop(
    interval: float,
    stop_event: asyncio.Event
) -> None:
    """
    异步循环处理器
    :param interval: 循环间隔
    :param stop_event: 全局停止事件
    """
    while not stop_event.is_set():  # 循环直到收到停止信号  
        try:
            model = await asyncio.to_thread(model_pool.get_model)
            # 使用模型进行推理处理
            result = await asyncio.to_thread(sync_process, model)
        except Exception as e:
            pass
        finally:
            await asyncio.to_thread(model_pool.release_model, model)
            await asyncio.sleep(interval)

if __name__ == "__main__":
    model_pool = ModelPool(pool_size=2)
    # 示例运行异步批量处理
    # asyncio.run(async_process())

    # stop_event = asyncio.Event()
    # tasks = []
    # for _ in range(2):  # 启动多个并发任务   
    #     task = asyncio.create_task(async_process_loop(1.0, stop_event))
    #     tasks.append((task))

    pass

    # 停止任务
    # stop_event.set()
    # 等待所有任务组安全退出
    # await asyncio.gather(*tasks)
    