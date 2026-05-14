# from .algl_gantry_position_node import run_single_node
# 测试纠偏功能时 启动 algl_gantry_position_node
# from .algl_gantry_position_data_collect_1010 import run_single_node
from .algl_gantry_position_node_test import run_single_node

def main():
    run_single_node()

if __name__ == "__main__":
    main()