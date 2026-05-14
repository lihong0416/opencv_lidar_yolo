def main_gantry_v2():
    from .algl_person_detect_gantry_node_v2 import run_single_node
    run_single_node()

def main_spreader_v2():
    from .algl_person_detect_spreader_node_v2 import run_single_node
    run_single_node()

if __name__ == "__main__":
    main_gantry_v2()