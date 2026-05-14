import multiprocessing


def main():
    multiprocessing.set_start_method('spawn')
    from .algl_stack_land_laser_detect_node import run_single_node
    run_single_node()

if __name__ == "__main__":
    main()