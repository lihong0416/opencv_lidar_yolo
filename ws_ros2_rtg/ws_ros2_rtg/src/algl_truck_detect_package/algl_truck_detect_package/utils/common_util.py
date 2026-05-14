import math

from algl_truck_detect_package.data_objects import TruckAlglResult, ContainerPos as TruckContainerPos, TruckModelResult
from rtg_algorithm_interfaces.msg import (
    ContainerPos,
    ImageData,
    RecognizeResult,
    GuidTask
)
from sensor_device_interfaces.msg import PlcMsg
from rtg_common_package.condition_utils import *


def is_valid_algl(res: TruckAlglResult) -> bool:
    return res.result != "none"


def create_recognize_result(res: TruckAlglResult, key: str) -> RecognizeResult:
    image_data = ImageData()
    image_data.image = res.image.image_path
    image_data.datetime = res.image.datetime
    return RecognizeResult(item=key, state=res.state, confident=res.confident, result=res.result, images=[image_data])


def create_container_pos(cntr_res_dict: dict[str, TruckContainerPos], cntr_key: str) -> ContainerPos:
    cntr = cntr_res_dict[cntr_key]
    return ContainerPos(
        container_x=float(cntr.container_x),
        container_y=float(cntr.container_y),
        container_z=float(cntr.container_z),
        container_t=float(cntr.container_t),
        container_size=cntr.container_size,
        container_fr="front" if cntr_key == "cntr1" else "rear",
    )


def is_out_camera_blind_spot(plc_info: PlcMsg, cid: str) -> bool:
    return (
        is_trolley_on_stack(plc_info)
        or (cid == "38" and plc_info.hoist_height > (11.5 if is_carry_container(plc_info) else 8.5))
        or (cid != '38' and not is_carry_container(plc_info) and plc_info.hoist_height > 20)
    )
    # return is_trolley_on_stack(plc_info) or (
    #     cid == "38" and plc_info.hoist_height > (10.5 if is_carry_container(plc_info) else 8.5)
    # )



def get_spreader_size(plc_info: PlcMsg, cid: str):
    spreader_map = {
        plc_info.spreader_20f: "20",
        plc_info.spreader_40f: "40",
        plc_info.spreader_45f: "45",
        plc_info.spreader20ft_cmd: "20",
        plc_info.spreader40ft_cmd: "40",
        plc_info.spreader45ft_cmd: "45",
    }
    return next((size for cond, size in spreader_map.items() if cond), None)


def select_best_truck_algl_res(
    algl_res_dict: dict[str, TruckAlglResult],
    min_confidence: float = 0.5,
    significant_gap: float = 0.4,
) -> str | None:
    """
    遍历结果字典，过滤掉 result 为 "none" 和置信度低于 min_confidence 的结果：
    1. 若存在某个 result 的最大置信度，显著高于其他所有 result（差值 >= significant_gap），
       则直接选该 result（在该 result 的样本中选置信度最高且最先出现的那个 cid）。
    2. 否则，在所有有效结果中：
       2.1 选相同 result 出现次数最多的；
       2.2 次数相同，选该 result 中置信度最高的；
       2.3 再相同，选第一个出现的有效结果。
    """

    # 1. 过滤掉无效 result 和低置信度结果
    valid_dict = {
        cid: res
        for cid, res in algl_res_dict.items()
        if res.result != "none" and res.confident >= min_confidence
    }

    if not valid_dict:
        return None

    items = list(valid_dict.items())

    # 2. 初始化统计映射（按 result 聚合）
    #    - count_map: 每种 result 出现次数
    #    - conf_map: 每种 result 的最大置信度
    #    - best_key: 按“投票规则”得到的最终 cid（作为 fallback）
    first_key, first_res = items[0]
    first_result = first_res.result
    first_conf = first_res.confident

    count_map: dict[str, int] = {first_result: 1}
    conf_map: dict[str, float] = {first_result: first_conf}

    best_key: str = first_key
    best_count = 1
    best_conf = first_conf

    # 同时记录每个 result 下，“置信度最高且最早出现的 cid”
    # 这样在触发“显著高于其他”规则时能直接返回
    top_cid_per_result: dict[str, tuple[float, str]] = {
        first_result: (first_conf, first_key)
    }

    # 3. 遍历剩下的元素，更新统计
    for cid, res in items[1:]:
        result = res.result
        conf = res.confident

        # 更新计数
        new_count = count_map.get(result, 0) + 1
        count_map[result] = new_count

        # 更新该 result 的最大置信度
        prev_max_conf = conf_map.get(result, -1.0)
        new_best_conf = max(prev_max_conf, conf)
        conf_map[result] = new_best_conf

        # 更新该 result 内部的“置信度最高且最早出现的 cid”
        prev_top = top_cid_per_result.get(result)
        if prev_top is None:
            # 第一次出现
            top_cid_per_result[result] = (conf, cid)
        else:
            prev_conf, prev_cid = prev_top
            # 更高置信度，或者置信度相等但之前的逻辑已经保证 prev_cid 更早，这里只在更高时替换
            if conf > prev_conf:
                top_cid_per_result[result] = (conf, cid)

        # 按原有投票规则更新“全局最优 result”
        if (new_count > best_count) or (new_count == best_count and new_best_conf > best_conf):
            best_count = new_count
            best_conf = new_best_conf
            best_key = cid

    # 4. 检查是否存在“置信度显著高于其他”的 result
    #    即：某个 result 的 max_conf - 其它所有 result 的 max_conf 均 >= significant_gap
    if len(conf_map) > 1:
        # 找出每个 result 的 (result, max_conf)
        result_confs = list(conf_map.items())
        # 排序方便理解（不是必须）
        result_confs.sort(key=lambda x: x[1], reverse=True)
        top_result, top_conf = result_confs[0]
        second_conf = result_confs[1][1]

        # 只要最高和第二高之间差值达到阈值，就认为“显著高”
        if top_conf - second_conf >= significant_gap:
            # 返回该 result 中“置信度最高且最早出现”的 cid
            _, top_cid = top_cid_per_result[top_result]
            return top_cid

    # 5. 否则，按原有投票规则的 best_key 返回
    return best_key


def is_can_update_algl_res(new_res: TruckAlglResult, old_res: TruckAlglResult) -> bool:
    if old_res.result != new_res.result:
        if new_res.confident >= old_res.confident or new_res.confident >= 0.96:
            return True
    return False

def update_algl_res_confident(new_res: TruckAlglResult, old_res: TruckAlglResult) -> None:
    if old_res.result == new_res.result:
        if new_res.confident > old_res.confident:
            old_res.confident = new_res.confident

def get_guid_on_position_distance(guid_task: GuidTask):
    truck_type = guid_task.truck_type.lower()
    size = str(guid_task.cntr_size)
    action = "pick" if guid_task.pick_or_drop == 1 else "drop"

    on_position_distance = 0.05
    if truck_type == "itk" and action == "drop":
        if size in ("20", "45"):
            on_position_distance = 0.10
        elif size == "40":
            on_position_distance = 0.20

    return on_position_distance

def filter_model_res_conf(model_res_list: list[TruckModelResult], conf_thresh: float = 0.4):
    return [res for res in model_res_list if res.score >= conf_thresh]

def get_filtered_lock_btn_and_cntr_size(lock_buttons: list) -> tuple[list, list, int]:
    """
    结合分组思想，通过计算同层相邻锁孔的像素距离来过滤锁孔，并动态推断集装箱尺寸。
    输入: lock_buttons (list[TruckModelResult])
    输出: (filtered_up_lock_button: list, filtered_down_lock_button: list, cntr_size: int)
    """
    # 1. 默认设置
    cntr_size = 40
    dis_threshold = 1400
    filtered_lock_button = []

    if not lock_buttons:
        # return filtered_lock_button, cntr_size
        return [], [], cntr_size

    # Y坐标阈值（上下层分界）
    Y_THRESHOLD = 600
    down_layer = []
    up_layer = []

    # 2. 高度分层
    for lock in lock_buttons:
        if lock.xywh[1] > Y_THRESHOLD:
            down_layer.append(lock)
        else:
            up_layer.append(lock)

    # 3. X轴降序排列（X越大越靠近车头），构建 pt1 - pt2 - pt3 顺序
    down_layer.sort(key=lambda x: x.xywh[0], reverse=True)
    up_layer.sort(key=lambda x: x.xywh[0], reverse=True)

    # 4. 定义图节点处理与距离校验逻辑 (内部函数)
    def process_layer_graph(pts: list) -> list:
        nonlocal cntr_size
        L = len(pts)
        kept_pts = []
        
        if L == 0:
            return kept_pts
            
        elif L == 4:
            # pt1-dis-pt2-dis-pt3-dis-pt4: 取点2和点3 (索引1和2)
            kept_pts.extend([pts[1], pts[2]])
            cntr_size = 45
            
        elif L == 3:
            # pt1-dis1-pt2-dis2-pt3: 计算两两像素距离
            d1 = math.hypot(pts[0].xywh[0] - pts[1].xywh[0], pts[0].xywh[1] - pts[1].xywh[1])
            d2 = math.hypot(pts[1].xywh[0] - pts[2].xywh[0], pts[1].xywh[1] - pts[2].xywh[1])
            
            # 寻找间距大于阈值的两个点
            if d1 > dis_threshold:
                kept_pts.extend([pts[0], pts[1]])
                cntr_size = 45
            elif d2 > dis_threshold:
                kept_pts.extend([pts[1], pts[2]])
                cntr_size = 45
            else:
                # 容错：如果不满足阈值，为了不丢目标默认全量保留
                kept_pts.extend(pts)
                
        elif L == 2:
            # pt1-dis-pt2
            d = math.hypot(pts[0].xywh[0] - pts[1].xywh[0], pts[0].xywh[1] - pts[1].xywh[1])
            if d > dis_threshold:
                kept_pts.extend([pts[0], pts[1]])
            else:
                # 距离不足阈值：取第二个点
                kept_pts.append(pts[1])
                # 集卡驶出的时候会输出45尺车位的锁孔
                cntr_size = 45 
                
        elif L == 1:
            kept_pts.append(pts[0])
            
        return kept_pts

    # 5. 分别遍历并处理上下两层图结构
    filtered_down = process_layer_graph(down_layer)
    filtered_up = process_layer_graph(up_layer)

    # # 6. 聚合为原来的格式
    # filtered_lock_button.extend(filtered_down)
    # filtered_lock_button.extend(filtered_up)

    # return filtered_lock_button, cntr_size
    return filtered_up, filtered_down, cntr_size