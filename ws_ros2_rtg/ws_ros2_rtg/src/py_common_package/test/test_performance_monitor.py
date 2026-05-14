import psutil
import GPUtil
from GPUtil import GPU

from py_common_package.data_objects.enums import SysResourcesEnum
from py_common_package.system.performance_monitor import ProcessPerformanceMonitor, calc_exec_time
from rtg_dao_package.db_logger import Db_handler, Db_logger


def test_psutil():
    p = psutil.Process()
    print("cpu:")
    print(p.cpu_num())
    print(p.cpu_percent(interval=1))
    print(p.cpu_times())
    print("memory:")
    print(p.memory_full_info())
    print(p.memory_percent())
    print("net:")
    print(p.connections())
    print("disk:")
    print(p.io_counters())
    print(p.ionice())


def test_gputil():
    gpus: list[GPU] = GPUtil.getGPUs()
    print("gpu:")
    GPUtil.showUtilization()
    for gpu in gpus:
        print("gpu.id:", gpu.id)
        print("GPU总量:", gpu.memoryTotal)
        print("GPU使用量:", gpu.memoryUsed)
        print("gpu使用占比:", gpu.memoryUtil * 100)


def test_processPerformanceMonitor():
    ppm = ProcessPerformanceMonitor(100,logger=Db_logger)
    ppm.run(SysResourcesEnum.cpu | SysResourcesEnum.memory)

    i = 900000000
    while i > 0:
        i = i - 1

    ppm.stop()
    Db_handler.close()
    assert ppm._is_stop == True

@calc_exec_time()
def exec_time():
    i = 90000000
    while i > 0:
        i = i - 1

def test_calc_exec_time():
    exec_time()