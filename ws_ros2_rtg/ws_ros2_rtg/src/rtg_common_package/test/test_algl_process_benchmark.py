
import multiprocessing as mp
from queue import Full
import random
import time

from rtg_common_package.base.process_base import (
    AlglProcessBase,
    AlglProcessContext,
    AlglProcessTask,
)


class BenchmarkProcess(AlglProcessBase):
    def load_model(self):
        print(f"[Worker-{self.process_id}] 模拟加载模型中...")
        time.sleep(0.2)
        self.processed_count = 0
        # 为每个队列准备独立的 last_end_time
        self.last_end_time = {
            qid: time.perf_counter() for qid in self.input_queue_dict.keys()
        }

    def do_run(self, data, frame, context, id):
        start = time.perf_counter()
        last_end = self.last_end_time[id]
        interval = start - last_end

        target_dur = random.uniform(0.100, 0.200)
        while (time.perf_counter() - start) < target_dur:
            pass

        end_time = time.perf_counter()
        exec_time = end_time - start

        # 更新当前这个队列自己的 last_end_time
        self.last_end_time[id] = end_time
        self.processed_count += 1

        return {
            "id": id,
            "interval": interval if self.processed_count > 1 else None,
            "exec_time": exec_time,
        }


# ============================================================
# 2️⃣ 上下文构造函数
# ============================================================
def make_context(use_simple: bool, n_inputs: int, process_id: str):
    input_q_dict = {
        str(i): (mp.SimpleQueue() if use_simple else mp.Queue(maxsize=1))
        for i in range(n_inputs)
    }
    output_q_dict = {
        str(i): (mp.SimpleQueue() if use_simple else mp.Queue(maxsize=2000))
        for i in range(n_inputs)
    }
    return AlglProcessContext(
        input_queue_dict=input_q_dict,
        output_queue_dict=output_q_dict,
        shm_pools={},
        process_id=process_id,
    )


# ============================================================
# 3️⃣ 主进程逻辑：汇总 interval 统计
# ============================================================
def run_experiment(use_simple: bool, total_tasks: int = 2000, interval: float = 0.04):
    context = make_context(use_simple, n_inputs=4, process_id=f"{'S' if use_simple else 'Q'}Proc")
    process = BenchmarkProcess(context)
    process.start()
    time.sleep(0.5)

    label = "SimpleQueue" if use_simple else "Queue(maxsize=1)"
    print(f"\n=== 启动 {label} 实验 ===")

    full_count = 0
    start_send = time.time()

    for i in range(total_tasks):
        for q in context.input_queue_dict.values():
            task = AlglProcessTask(use_shm=False, payload=i, context={"ts": time.time()})
            try:
                q.put_nowait(task)
            except Full:
                full_count += 1
        time.sleep(interval)

    send_elapsed = time.time() - start_send
    print(f"[主进程] 投喂完毕, 用时 {send_elapsed:.2f}s (put失败次数 {full_count})")

    # 等子进程处理完成
    process.join(timeout=15)
    if process.exitcode is None:
        process.terminate()

    # 聚合结果
    for k, result_q in context.output_queue_dict.items():
        intervals = []
        execs = []
        while not result_q.empty():
            item = result_q.get()
            if isinstance(item, dict) and item.get("interval") is not None:
                intervals.append(item["interval"])
                execs.append(item["exec_time"])

        count = len(intervals) + 1  # 第一条未统计
        e_count = len(execs)

        if intervals:
            avg_ms = sum(intervals) / len(intervals) * 1000
            min_ms = min(intervals) * 1000
            max_ms = max(intervals) * 1000
        else:
            avg_ms = min_ms = max_ms = 0.0

        if intervals:
            avg2_ms = sum(execs) / len(execs) * 1000
            min2_ms = min(execs) * 1000
            max2_ms = max(execs) * 1000
        else:
            avg2_ms = min2_ms = max2_ms = 0.0

        print(
            f"[{k}结果] {label}: 执行任务 {count}/{total_tasks}, "
            f"平均间隔={avg_ms:.3f} ms, 最小={min_ms:.3f} ms, 最大={max_ms:.3f} ms, \n"
            f"平均执行={avg2_ms:.3f} ms, 最小={min2_ms:.3f} ms, 最大={max2_ms:.3f} ms, "
        )


# ============================================================
# 4️⃣ 入口
# ============================================================
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    run_experiment(use_simple=False)
