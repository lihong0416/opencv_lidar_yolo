from .algl_side_safety_node_test import run_single_node

def main():
    run_single_node()

def main_v2():
    from .algl_side_safety_node_v2 import run_single_node
    run_single_node()


if __name__ == "__main__":
    main()