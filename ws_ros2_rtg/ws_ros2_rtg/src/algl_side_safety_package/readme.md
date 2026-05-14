# 配置参数（每一台机要修改的）
1、相机配置参数 camera_matrix / dist_coeffs
TODO 待实现

## 防压导板 
board_smash_detect_node -  process_board_smash - service_id 20 

使用传感器 
plc 判断触发条件 
c22 判断导板偏移距离
imu 倾角判断异常碰撞

订阅消息 
task_exec_status 
        task_truck_type - 内集卡车板才会有防压 
        task_object_height - 作业对象目标高度 2.6/2.9区分不同参数
TruckLandPos 
        land_y 大车方向放箱位置
        land_x 小车方向放箱位置

判断逻辑
1、视觉判断 - 吊具位置/车板位置相对距离 -  
2、imu - 倾角时序信号异常检测 - 目前根据不同位置区分碰撞场景，给不同参数
3、pos - 着箱位置异常数值 - 目前大车方向偏离0.25 / 小车方向0.3 认为故障


## 20尺侧面
20ft_side_safe_node - process_cabin_smash/process_side_safe - serviceid=21
使用传感器 C15-L15 C16-L16
订阅消息 
    TruckDetectMsg
        region_has_truck 区域内是否有集卡
        truck_direction 集卡朝向
处理进程
    process_cabin_smash 处理车头防砸 - 根据吊具尺寸判断防砸范围 / 侧面检测车头位置 做区域判断
        notice 车头前方有反光镜 - 额外增加50cm余量，对应约240像素
    process_side_safe 处理锁钮检测/集卡防吊起
        输入裁剪与叠加后的点云 TODO 目前看上去起升移动时效果不好，用静止时的好一些

## 40尺侧面
40ft_side_safe_node - process_cabin_smash/process_side_safe - serviceid=22
使用的传感器 C14-L14 C17-L17
订阅消息 
    TruckDetectMsg
        region_has_truck 区域内是否有集卡
        truck_direction 集卡朝向
处理进程
    process_cabin_smash 处理车头防砸 - 根据吊具尺寸判断防砸范围 / 侧面检测车头位置 做区域判断
        notice 车头前方有反光镜 - 额外增加50cm余量，对应约240像素
    process_side_safe 处理锁钮检测/集卡防吊起
        输入裁剪与叠加后的点云 TODO 目前看上去起升移动时效果不好，用静止时的好一些


## output
### LockDetMsg
是否有锁钮
data：
    img / 
    pcd /
锁钮位置
对应传感器

### TruckUpMsg
集卡是否被提起
data：
    img
    pcd
对应传感器

### 
外集卡是否压到锁头
（着箱时是否还能检测出相应位置的车板锁头）

