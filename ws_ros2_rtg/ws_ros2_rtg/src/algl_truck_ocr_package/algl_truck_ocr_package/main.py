from .algl_truck_ocr_mul_node import run_single_node
import multiprocessing

def main():
    multiprocessing.set_start_method("spawn", force=True)  # 确保使用 spawn 方法启动子进程
    run_single_node()
    
if __name__ == "__main__":
    main()