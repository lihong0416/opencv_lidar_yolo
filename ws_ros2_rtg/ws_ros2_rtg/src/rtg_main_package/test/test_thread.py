
import multiprocessing
from operator import mul
import threading

from py_common_package.data_objects.enums import SysResourcesEnum

from py_common_package.system.performance_monitor import ProcessPerformanceMonitor

    
def worker(i):
    print(f"worker {i} started")
    while True:
        res = 1
        for j in range(1, 100000):
            res = mul(res, j)
    print(f"worker {i} finished")

def test_thread():
    ppm = ProcessPerformanceMonitor()
    ppm.run(SysResourcesEnum.cpu)
    core_num = multiprocessing.cpu_count() + 2
    p_list = []
    for i in range(core_num):
        p = threading.Thread(target=worker, args=(i,))
        p.start()
        p_list.append(p)

    for p in p_list:
        p.join()

    

