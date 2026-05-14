import os
import time

class move_step_record:
    def __init__(self, tag: str = "") -> None:
        self.start_time: float = 0.0
        self.start_pos: float = 0.0
        self.target_pos: float = 0.0
        self.end_time: float = 0.0
        self.end_pos: float = 0.0
        self.cost_time: float = 0.0
        self.tag = tag

    def set_start_info(self, start_time: float, start_pos: float, target_pos: float):
        self.start_time = start_time
        self.start_pos = start_pos
        self.target_pos = target_pos

    def set_end_info(self, end_time: float, end_pos: float):
        self.end_time = end_time
        self.end_pos = end_pos
        self.cost_time = self.end_time - self.start_time

    def gen_record_str(self, ):
        format_start_time = time.strftime("%H:%M:%S", time.localtime(self.start_time))
        res_str = f"tag:{self.tag}, start_time:{format_start_time}, start_pos:{self.start_pos:.3f}m, target_pos:{self.target_pos:.3f}m, end_pos:{self.end_pos:.3f}m, cost_time:{self.cost_time:.3f}s"
        return res_str

class task_time_record:
    def __init__(self, ):
        self.save_root = "./task_record"
        self.task_id: str = ""
        self.action_index: int = 0
        self.action_type: int = 1 # 1=park 2=抓箱 3=放箱
        self.target_row_no: str = "00"
        self.target_tier_no: int = 0
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.move_step_record_list: list[move_step_record] = []

    def set_start(self, task_id: str, action_index: int, action_type: int, 
                  target_row_no: str, target_tier_no: int, start_time: float):
        self.task_id = task_id
        self.action_index = action_index
        self.action_type = action_type
        self.target_row_no = target_row_no
        self.target_tier_no = target_tier_no
        self.start_time = start_time
        self.end_time = start_time

    def set_end(self, end_time: float):
        self.end_time = end_time
        self.save_record()

    def save_record(self, ):    
        format_start_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime(self.start_time)) 
        save_dir = os.path.join(self.save_root, f"{format_start_time}_taskid_{self.task_id}_actionindex_{self.action_index}")
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, "task_record.txt")   
        with open(file_path, mode="w", encoding="utf-8") as f:
            f.write(f"task_id:{self.task_id}, action_index:{self.action_index}, start_time:{format_start_time}, total_cost:{(self.end_time-self.start_time):.3f}s"+"\n")
            f.write(f"action_type:{self.action_type}, target_row_no:{self.target_row_no}, target_tier_no:{self.target_tier_no}, "+"\n")
            for item in self.move_step_record_list:
                f.write(item.gen_record_str()+"\n")


class step_csv_record:
    def __init__(self, task_id: str, action_index: int, tag: str = ""):
        save_root = "./task_record"
        save_dir = os.path.join(save_root, f"taskid_{task_id}_actionindex_{action_index}")
        os.makedirs(save_dir, exist_ok=True)
        self.save_path = os.path.join(save_dir, f"{tag}_move_step.csv")
        
    def record_info(self, t: float, ref: float, pos: float, vel: float):
        pass
    