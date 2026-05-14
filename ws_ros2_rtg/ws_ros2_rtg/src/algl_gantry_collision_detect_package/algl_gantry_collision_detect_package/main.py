def main():
    from .algl_gantry_collision_detect_node import run_all
    run_all()

def main_v2():
    from .algl_gantry_collision_detect_node_v2 import run_single_node
    run_single_node()

def main_truck_v2():
    from .algl_gantry_side_truck_detect_node_v2 import run_single_node
    run_single_node()


if __name__ == "__main__":
    main()