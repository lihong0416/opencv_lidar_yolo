import multiprocessing as mp
from collections import deque
from typing import Dict, List, Tuple, Optional, Any
import bisect
import copy
import time

class DataSynchronizerProcess:
    def __init__(self, config: Dict[str, Dict[str, Any]]):
        """
        多进程数据同步器（独立进程运行）
        
        参数:
            config: 同步配置字典，示例:
                {
                    "lidar": {
                        "max_len": 20,
                        "delay": 0.20,
                        "trigger": 0
                    },
                    "camera": {
                        "max_len": 30,
                        "delay": 0.10,
                        "trigger": 1
                    }
                }
        """
        self.config = config
        self.input_queue = mp.Queue()  # 主进程发送数据的队列
        self.output_queue = mp.Queue() # 同步结果返回队列
        self.process = mp.Process(
            target=self._run_process,
            daemon=True
        )
        self.process.start()
        print(f"启动数据同步进程 (PID: {self.process.pid})")

    def _run_process(self):
        """同步器进程的主循环"""
        # 初始化数据结构（在子进程中）
        recent_data = {
            dtype: deque(maxlen=params['max_len'])
            for dtype, params in self.config.items()
        }
        synced_groups = deque(maxlen=10)
        time_window = 0.05

        while True:
            # 非阻塞获取数据（避免CPU空转）
            try:
                item = self.input_queue.get(timeout=0.1)
                if item is None:  # 收到终止信号
                    break
                    
                data_type, timestamp, data = item
                self._add_data(
                    recent_data, synced_groups,
                    data_type, timestamp, data, time_window
                )
            except mp.queues.Empty:
                pass

            # 检查是否有同步结果需要发送
            if synced_groups:
                self.output_queue.put(list(synced_groups))
                synced_groups.clear()

    def _add_data(self, recent_data, synced_groups, data_type, timestamp, data, time_window):
        """进程内部的数据添加方法"""
        if data_type not in recent_data:
            return

        # 应用延迟补偿
        adjusted_ts = timestamp - self.config[data_type]['delay']
        recent_data[data_type].append((adjusted_ts, data))

        # 触发同步检查
        if self.config[data_type]['trigger'] == 1:
            self._find_synced_groups(recent_data, synced_groups, adjusted_ts, time_window)

    def _find_synced_groups(self, recent_data, synced_groups, current_ts, time_window):
        """进程内部的同步逻辑"""
        candidates = {}
        for dtype in recent_data:
            if not recent_data[dtype]:
                continue

            # 二分查找最近的时间戳
            data_queue = list(recent_data[dtype])
            idx = bisect.bisect_left(data_queue, (current_ts,))
            
            # 处理边界情况
            if idx == 0:
                best_ts, best_data = data_queue[0]
            elif idx == len(data_queue):
                best_ts, best_data = data_queue[-1]
            else:
                prev_ts, prev_data = data_queue[idx-1]
                next_ts, next_data = data_queue[idx]
                if abs(prev_ts - current_ts) < abs(next_ts - current_ts):
                    best_ts, best_data = prev_ts, prev_data
                else:
                    best_ts, best_data = next_ts, next_data

            candidates[dtype] = (best_ts, best_data)
            recent_data[dtype] = deque(data_queue, maxlen=self.config[dtype]['max_len'])

        # 检查时间窗口
        if len(candidates) == len(self.config):
            timestamps = [ts for ts, _ in candidates.values()]
            if max(timestamps) - min(timestamps) <= time_window:
                print(f"同步成功{max(timestamps) - min(timestamps)}")
                synced_groups.append({
                    'data': {dtype: data for dtype, (_, data) in candidates.items()},
                    'timestamp': sum(timestamps) / len(timestamps)
                })
            else:
                print(f'同步失败{max(timestamps) - min(timestamps)}')

    def add_data(self, data_type: str, timestamp: float, data: Any):
        """主进程调用：发送数据到同步进程"""
        self.input_queue.put((data_type, timestamp, data))

    def get_synced_data(self) -> List[Dict[str, Any]]:
        """主进程调用：获取同步结果"""
        results = []
        while True:
            try:
                results.extend(self.output_queue.get_nowait())
            except mp.queues.Empty:
                break
        return results

    def stop(self):
        """安全停止同步进程"""
        self.input_queue.put(None)
        self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.terminate()
        print("同步进程已停止")