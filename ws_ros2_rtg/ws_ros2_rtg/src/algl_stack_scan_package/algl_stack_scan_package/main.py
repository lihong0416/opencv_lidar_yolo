import multiprocessing
from .algl_stack_scan_node import run_single_node

def main():
    multiprocessing.set_start_method("spawn", force=True)
    run_single_node()

if __name__ == "__main__":
    main()