import time
import functools
from datetime import datetime
from typing import List, Optional
import threading


class StatSeries:
    """聚合统计：支持 O(1) 的 max/min/avg 计算，不存储所有样本。"""

    __slots__ = ("count", "sum", "max_value", "min_value")

    def __init__(self):
        self.count = 0
        self.sum = 0.0
        self.max_value: Optional[float] = None
        self.min_value: Optional[float] = None

    def add(self, value: float):
        self.count += 1
        self.sum += value
        self.max_value = value if self.max_value is None else max(self.max_value, value)
        self.min_value = value if self.min_value is None else min(self.min_value, value)

    @property
    def avg(self) -> Optional[float]:
        return self.sum / self.count if self.count > 0 else None

    @property
    def max(self) -> Optional[float]:
        return self.max_value

    @property
    def min(self) -> Optional[float]:
        return self.min_value

    def __repr__(self):
        return f"n={self.count}, max={self.max:.2f}, min={self.min:.2f}, avg={self.avg:.2f}" if self.count else "empty"


class CallbackMetrics:
    """单回调性能统计。"""

    __slots__ = ("name", "cost", "interval", "delay")

    def __init__(self, name: str):
        self.name = name
        self.cost = StatSeries()
        self.interval = StatSeries()
        self.delay = StatSeries()

    def add(self, cost=None, interval=None, delay=None):
        if cost is not None:
            self.cost.add(cost)
        if interval is not None:
            self.interval.add(interval)
        if delay is not None:
            self.delay.add(delay)


class CallbackPerformanceMetrics:
    """全局性能汇总结构。"""

    __slots__ = "callbacks"

    def __init__(self, callback_names: List[str]):
        self.callbacks = {name: CallbackMetrics(name) for name in callback_names}

    def add(self, name, cost, interval=None, delay=None):
        self.callbacks[name].add(cost, interval, delay)

    def summary(self) -> str:
        lines = ["\n性能汇总报告："]
        for name, metric in self.callbacks.items():
            if metric.cost.count == 0:
                continue
            
            def safe(v, fmt="{:.3f}", default="--"):
                try:
                    return fmt.format(v) if v is not None else default
                except Exception:
                    return default

            # ===== 新增：根据平均间隔算平均 FPS =====
            avg_interval = getattr(metric.interval, "avg", None)
            avg_fps = 1.0 / avg_interval if (avg_interval is not None and avg_interval > 0) else None
            # =====================================

            lines.append(
                f"  {name:<15} | 调用={getattr(metric.cost, 'count', 0):5d} | "
                f"执行avg={safe(getattr(metric.cost, 'avg', None))} ±({safe(getattr(metric.cost, 'min', None))}~{safe(getattr(metric.cost, 'max', None))}) ms | "
                f"间隔avg={safe(getattr(metric.interval, 'avg', None), '{:.3f}')} ±({safe(getattr(metric.interval, 'min', None))}~{safe(getattr(metric.interval, 'max', None))}) s | "
                f"延迟avg={safe(getattr(metric.delay, 'avg', None), '{:.3f}')} ±({safe(getattr(metric.delay, 'min', None))}~{safe(getattr(metric.delay, 'max', None))}) s | "
                f"FPS(avg)={safe(avg_fps, '{:.2f}')}"
            )
        return "\n".join(lines)


def CallbackPerformanceMonitor(callbacks: List[str] = []):
    def decorator(cls):
        if not callbacks:
            return cls

        class Wrapped(cls):
            def __init__(self, *args, **kwargs):
                self._last_call_times = {}
                self._perf_metrics = CallbackPerformanceMetrics(callbacks)
                self.__wrapper_cache__ = {}
                self._cache_lock = threading.Lock()
                super().__init__(*args, **kwargs)
                import atexit
                atexit.register(self._print_perf_summary)

            def __getattribute__(self, name):
                d = object.__getattribute__(self, "__dict__")
                if name in d:
                    return d[name]
                
                wrapper_cache = d.get("__wrapper_cache__", {})
                if name in wrapper_cache:
                    return wrapper_cache[name]

                attr = super().__getattribute__(name)

                if callable(attr) and name in callbacks:

                    @functools.wraps(attr)
                    def wrapper(*args, **kwargs):
                        logger = getattr(self, "logger", None) or getattr(cls, "logger", None)

                        msg_timestamp = None
                        id = -1
                        if args:
                            msg = args[0]
                            id = args[1] if len(args) > 1 else -1
                            try:
                                header = getattr(msg, "header", None)
                                if header and hasattr(header, "stamp"):
                                    stamp = header.stamp
                                    msg_timestamp = stamp.sec + stamp.nanosec * 1e-9
                                elif hasattr(msg, "timestamp"):
                                    stamp = msg.timestamp
                                    if isinstance(stamp, datetime):
                                        msg_timestamp = stamp.timestamp()
                                    elif isinstance(stamp, (float, int)):
                                        msg_timestamp = float(stamp)
                            except AttributeError:
                                pass
                        delay = time.time() - msg_timestamp if msg_timestamp else None

                        start = time.perf_counter()
                        result = attr(*args, **kwargs)
                        cost = (time.perf_counter() - start) * 1000

                        now = time.time()
                        last = self._last_call_times.get(name)
                        interval = now - last if last else None
                        self._last_call_times[name] = now

                        self._perf_metrics.add(name, cost, interval, delay)

                        log_line = (
                            f"{cls.__name__}.{name}-{id} | "
                            f"执行={cost:.2f}ms | "
                            f"延迟={(delay if delay is not None else 0):.3f}s | "
                            f"间隔={(interval if interval is not None else 0):.3f}s"
                        )
                        if logger and hasattr(logger, "info"):
                            logger.info(log_line)
                        else:
                            print(f"[{datetime.now().strftime('%H:%M:%S')}] {log_line}")

                        return result

                    with self._cache_lock:
                        wrapper_cache[name] = wrapper
                        self.__wrapper_cache__ = wrapper_cache
                        return wrapper
                return attr

            def _print_perf_summary(self):
                try:
                    report = self._perf_metrics.summary()
                    logger = getattr(self, "logger", None)
                    if logger and hasattr(logger, "info"):
                        logger.info(report)
                    else:
                        print(report)
                except Exception as e:
                    print(f"[PerfMonitor] final summary error: {e}")

        return Wrapped

    return decorator