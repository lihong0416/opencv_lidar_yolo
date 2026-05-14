import time
import GPUtil
import psutil
import threading
import subprocess

from .freq_controller import FreqController

from ..data_objects.enums import SysResourcesEnum


def calc_exec_time(logger=None, print_out: bool = True):
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()  # 记录开始时间
            result = func(*args, **kwargs)  # 执行原函数
            end_time = time.perf_counter()  # 记录结束时间
            msg = f"函数 {func.__name__} 的执行时间为: {end_time - start_time:.9f} 秒"
            if logger:
                logger.debug(msg)
                if print_out:
                    print(msg)
            else:
                print(msg)
            return result

        return wrapper

    return decorator


class RunningStat:
    """O(1) 内存实时统计结构"""

    __slots__ = ("count", "sum", "min", "max")

    def __init__(self):
        self.count = 0
        self.sum = 0.0
        self.min = float("inf")
        self.max = float("-inf")

    def update(self, value: float | None):
        if value is None:
            return
        self.count += 1
        self.sum += value
        if value < self.min:
            self.min = value
        if value > self.max:
            self.max = value

    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0

    def summary(self, label: str, unit: str = "") -> str:
        if self.count == 0:
            return f"{label}: 暂无采样"
        return f"{label}: 平均={self.avg():.2f}{unit}, 最小={self.min:.2f}{unit}, 最大={self.max:.2f}{unit}"


class ProcessPerformanceMonitor:
    """进程 + 子进程资源监视器，含平均/最小/最大统计，FC 控制频率"""

    def __init__(self, freq_ms: int = 1000, logger=None):
        self.fc = FreqController(freq_ms / 1000)
        self.logger = logger
        self.p = psutil.Process()
        self._is_stop = True
        self.running_thread = None
        self._sys_resources = SysResourcesEnum(0)
        self._include_children = True

        # 统计
        self._cpu_stat = RunningStat()
        self._mem_stat = RunningStat()
        self._gpu_stats: Dict[int, RunningStat] = {}

    def run(self, sys_resources: SysResourcesEnum, include_children: bool = True):
        """启动资源监视器"""
        self._sys_resources = sys_resources
        self._include_children = include_children

        if not self._is_stop or sys_resources in (0, None):
            return

        self.running_thread = threading.Thread(
            name="process_performance_monitor_thread",
            target=self._get_process_info,
            daemon=True,
        )

        self._is_stop = False
        print("资源监视器开始运行")
        print(f"当前进程 {self.p.pid}:{self.p.name()}")
        print(f"执行文件: {self.p.exe()}")
        self.running_thread.start()

    def _get_all_related_pids(self) -> set[int]:
        """返回当前进程及所有子进程 pid 集合"""
        pids = {self.p.pid}
        if self._include_children:
            try:
                for c in self.p.children(recursive=True):
                    pids.add(c.pid)
            except psutil.NoSuchProcess:
                pass
        return pids

    def _get_gpu_process_memory(self, all_pids: set[int]) -> dict[str, int]:
        """获取指定PID集合在各GPU上的显存使用情况"""
        gpu_proc_mem = {}
        try:
            result = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,gpu_uuid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                encoding="utf-8",
                stderr=subprocess.DEVNULL,
                timeout=5,  # 添加超时防止卡死
            )

            for line in result.strip().split("\n"):
                if line.strip():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 3:
                        pid_str, gpu_uuid, used_mem = parts
                        if int(pid_str) in all_pids:
                            gpu_proc_mem[gpu_uuid] = gpu_proc_mem.get(gpu_uuid, 0) + int(used_mem)

        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            # nvidia-smi 不可用或执行失败
            pass
        except Exception as e:
            if self.logger:
                self.logger.warning(f"获取GPU进程显存失败: {e}")

        return gpu_proc_mem

    def _get_process_info(self):
        msg_buffer: list[str] = []

        while not self._is_stop:
            self.fc.update()

            if self._sys_resources == 0:
                continue

            msg_buffer.append(f"[进程: {self.p.name()}({self.p.pid})]")
            all_pids = self._get_all_related_pids()

            # CPU
            if self._sys_resources & SysResourcesEnum.cpu:
                cpu_total = self.p.cpu_percent(0.1)
                if self._include_children:
                    for c in self.p.children(recursive=True):
                        try:
                            cpu_total += c.cpu_percent(0.1)
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                self._cpu_stat.update(cpu_total)
                msg_buffer.append(f"[CPU使用率: {cpu_total:.1f}%]")

            # Memory
            if self._sys_resources & SysResourcesEnum.memory:
                total_mem = self.p.memory_info().rss
                if self._include_children:
                    for c in self.p.children(recursive=True):
                        try:
                            total_mem += c.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                total_mb = total_mem / 1024 / 1024
                self._mem_stat.update(total_mb)
                msg_buffer.append(f"[内存占用: {total_mb:.1f}MB]")

            # GPU
            if self._sys_resources & SysResourcesEnum.gpu:
                try:
                    gpus = GPUtil.getGPUs()
                    gpu_proc_mem = self._get_gpu_process_memory(all_pids)

                    for gpu in gpus:
                        # 进程显存使用
                        process_mem_mib = gpu_proc_mem.get(gpu.uuid, 0)
                        mem_stat = self._gpu_stats.setdefault(gpu.id, RunningStat())
                        mem_stat.update(process_mem_mib)

                        # 显存使用百分比
                        mem_percent = (process_mem_mib / gpu.memoryTotal) * 100 if gpu.memoryTotal > 0 else 0

                        if process_mem_mib > 0:
                            msg_buffer.append(
                                f"[GPU-{gpu.id}: "
                                f"本进程显存={process_mem_mib} MiB/{gpu.memoryTotal:.0f} MiB "
                                f"({mem_percent:.1f}%)]"
                            )
                        else:
                            msg_buffer.append(f"[GPU-{gpu.id}: 本进程显存=未使用]")

                except Exception as e:
                    msg_buffer.append(f"[GPU监控异常: {type(e).__name__}]")

            # 输出
            msg = "\n".join(msg_buffer)
            if self.logger:
                self.logger.debug(msg)
            else:
                print(msg)

            msg_buffer.clear()

    def stop(self):
        """结束采样并输出统计汇总"""
        self._is_stop = True
        if self.running_thread:
            self.running_thread.join()

        print("资源监视器停止运行")
        print("=========== 统计汇总信息 ===========")

        print(self._cpu_stat.summary("CPU使用率", "%"))
        print(self._mem_stat.summary("内存占用", "MiB"))

        for gid, stat in self._gpu_stats.items():
                print(stat.summary(f"GPU-{gid} 显存占用", "MiB"))

        print("==================================")
