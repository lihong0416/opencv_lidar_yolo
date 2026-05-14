
# from .test_node_0918 import run_single_node
# from .algl_gantry_node_0922 import run_single_node

import multiprocessing
def main():
    multiprocessing.set_start_method('spawn')
    from .algl_stack_land_detect_mul_node import run_single_node
    run_single_node()

def main_3m():
    multiprocessing.set_start_method('spawn')
    from .algl_stack_land_deteck_3model import run_single_node
    run_single_node()

def main_3m_test():
    multiprocessing.set_start_method('spawn')
    from .algl_stack_land_deteck_3model_test import run_single_node
    run_single_node()

def main_v2():
    multiprocessing.set_start_method('spawn')
    from .algl_stack_land_deteck_node_v2 import run_single_node
    run_single_node()

if __name__ == "__main__":
    main()