# 不同设备检测需要修改的
algl truck detect node
判断切换相机的位置
if self.plc_info.trolley_pos < 2.5 and self.plc_info.hoist_height > 11:

识别结果可能会出现的区域
work_area = {
            '20':{'left':1280, 'right':1210},
            '40':{'left':600, 'right':2885},
            '45':{'left':0, 'right':0}
        }
判断集装箱是否在作业区域内
if (x_target - truck_cntr_border) < 35:
判断车头是否在作业区域内
if (x_target - truck_head_border) < 105

if self.guid_pos_dict[cam]['huge_cntr'][0][2] > self.cntr_size[cam]['20'] + 300:
    result = '111'
else:
    # 误识别处理

det utils
DETECT_AREA = {
            '38': [0, 0, 3530, 0, 3530, 1525, 0, 1525],
            '19': [0, 600, 1427, 555, 2560, 560, 2560, 845, 1460, 876, 0, 850],
            '20': [0, 585, 2560, 585, 2560, 910, 0, 910]
        }

相机视野下40尺箱大小多少像素
        self.cntr_size = {
            19: {'40': 950, '20': 470},
            20: {'40': 950, '20': 470},
            38: {'40': 1500, '20': 1100}
        }

def calc_guide_part(self, cam):
    '''
    集卡需要移动的方向 1=到位 2=向左 3=向右 0=不在视野中
    '''
    
    params = {
        '19': {'guid_c': 1490, 'trolley_c':700},
        '20': {'guid_c': 1000, 'trolley_c':740},
        '38': {'guid_c': 1740, 'trolley_c': 750}
    }
if cam in ['19', '20']:
    self.truck_distance[cam] = 0.01 * 1.592 * abs(c_x - guid_c)
    # 车道中心是0.5 + 偏移量
    self.car_target_y[cam] =  0.5 - 0.01 * 1.582 * (c_y - trolley_c)
else:
    self.truck_distance[cam] = 0.01 * 0.377358491 * abs(c_x - guid_c)
    self.car_target_y[cam] =  0.5 - 0.01 * 0.476190476 * (c_y - trolley_c)

if self.truck_distance[cam] < 0.15:
if (self.guid_state[cam] == 1) and (self.truck_distance[cam] < 0.10):
引导偏移量参数
self.offset_params = {


旋转矫正精度
img = self.rotate_image(img, 1.5) 

# algl_service_config
name, service_id, device_topic_id
algl_truck_detect_package, 9, [id19, id20, id38]

# input 
    c8 / c9 
    c22 根据小车/起升位置做切换
两个相机分别回调处理，但是可以定时给汇总的识别结果输出

收取 guid task
bool in_guid # 是否处于引导任务中
string lane_id # 车道id 默认为0
int32 pick_or_drop # 抓箱or放箱 抓放类型 1=抓 2=放
string truck_id # 任务中集卡车号
bool ignore_truck # 是否忽略集卡车号进行引导
int32 cntr_size # 20/40/45
string truck_pos # front=前 center=中 rear=后
string truck_type # ITK内集卡，OTK外集卡，AIV无人车

c8/c9/c22 检测集卡位置


# output 
/*集卡检测相关结果*/
#== VI002 ==# 集卡检测/定位结果  
bool has_truck  作业区域内有无集卡
int tracking_id 目标跟踪id，区分检测集卡
string lane_id 车道号，默认"00"
string truck_type 车辆类型，ITK内集卡，OTK外集卡，AIV无人车
<!-- string chassis_type 车架类型 #字段待定 -->
string truck_direction left=左 right=右 none=未知 （电气房侧面向动力房侧）
string truck_load_state 载箱状态000=无箱 100=前20尺 001=后20尺 010=中20尺 111=大箱40尺 121=大箱45尺 101=双箱
recognize_details HashMap<String,RecognizeResult> # truck_type / truck_direction / truck_load_state
#== VI008 ==# 定位结果
float truck_x 目标集卡小车方向位置
float truck_y 目标集卡大车方向位置
float truck_z 目标集卡起升高度(预留点云处理的调用)
float truck_t 目标集卡扭角，单位rad
int container_count 集装箱数量
list[] container_pos (注意msg里面定义)
    float container_x 目标集装箱小车方向位置
    float container_y 目标集装箱大车方向位置
    float container_z 目标集装箱高度，单位rad （高度可以放在用iso号判断，或者小车架上点云）
    float container_t 目标集装箱扭角，单位rad
    float container_size 目标集装箱类型
float container_gap float   （集装箱数量>1时填写）双箱间距，单位m
bool container_height_not_equal     （集装箱数量>1时填写）双箱高度不一致
#== 安全识别相关 ==# 
int32 anti_truck_cabin_smash # 车头防砸 0无 / 1有
int32 anti_truck_container_smash # 集卡带箱防砸 0无 / 1有

/*集卡引导相关结果*/
int32 guid_state # 引导状态，0=未引导 1=引导中 2=引导到位 3=故障
float32 truck_distance # 集卡距离作业位置行驶距离
int32 truck_move_direction # 集卡需要移动的方向 1=到位 2=向左 3=向右 0=不在视野中
int32 has_truck # 0=无集卡 1=有集卡
float32 car_target_y # 集卡小车方向位置

# 测例
./test 抓/放 - 前20尺箱/20尺箱/中40尺箱/中45尺箱
test_pick_front20
test_drop_front20
test_pick_rear20
test_drop_rear20
test_pick_40
test_drop_40
test_pick_45
test_drop_45