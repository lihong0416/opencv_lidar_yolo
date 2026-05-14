std_msgs/Header header
bool in_guid # 是否处于引导任务中
string lane_id # 车道id 默认为0
int32 pick_or_drop # 抓箱or放箱 抓放类型 1=抓 2=放
string truck_id # 任务中集卡车号
bool ignore_truck # 是否忽略集卡车号进行引导
int32 cntr_size # 20/40/45
string truck_pos # front=前 center=中 rear=后
string truck_type # ITK内集卡，OTK外集卡，AIV无人车