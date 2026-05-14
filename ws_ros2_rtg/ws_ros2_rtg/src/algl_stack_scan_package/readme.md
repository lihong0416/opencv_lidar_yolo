# 修改配置
1、相机参数 camera_matrix / dist_coeffs
2、配准参数 self.pc_to_cam
3、

# 相关启动
ros2 launch src/rtg_camera_package/launch/rtg_camera_node_launch.py
ros2 launch src/livox_ros_driver2/launch/msg_HAP_launch.py
ros2 launch src/rtg_plc_package/launch/rtg_plc_node_launch.py
ros2 launch src/rtg_rtk_package/launch/rtg_rtk_node_launch.py
ros2 launch src/algl_gantry_position_package/algl_gantry_position_node


# algl_service_config
name, service_id, device_topic_id
algl_stack_scan_package, 8, [id1, id2, id3, id4, id12, id13]

# input 
c1 - id12
c2 - id13
L1 - id1
L1-imu
L2 - id2
L2-imu
L3 - id3
L3-imu
L4 - id4
L4-imu
plc - id35
gantry_pos

修改 - algl_service_config



# output
## BayScanMsg 贝扫
| item | type | detail |
| :---- | ----: | :----: |
| bay_no | string | 贝位号 |
| gantry_pos | float | 大车坐标 |
| block | string | 堆场号 |
| top_object_height | float | 当前贝位目标物位置高度，在非箱区区域时表示当前位置做高物体高度 |
| adjacent_top_object_height | float | 当前贝位大车方向相邻物体最高位置高度 |
| bay_profile | SlotScanResult[] | 在非箱区区域时为空 |
| bay_size | int | 贝位尺寸 20/40/ |

**|SlotScanResult item|**
| item | type | detail |
| :---- | ----: | :----: |
row_index | int | 排位序号，从靠近车道的第一排为1
container_size | string | 集装箱尺寸,"20f"-20尺集装箱,"40f"-40尺集装箱,"D20f"-双20,“empty”-空，"left20f"-偶数贝左侧有20尺，"right20f"-偶数贝右侧有20尺“45f”-45尺集装箱，"other"-其他
tier | int | 层高
target_object_height | float | 当前排位目标物位置高度
adjacent_left_object_height | float | 当前排位大车左侧相邻物体最高位置高度
adjacent_right_object_height | float | 当前排位大车右侧相邻物体最高位置高度
container_pos | float[3] | 集装箱坐标
top_container_detect_state | int | 最上层集装箱箱型识别状态 0=未识别 1=已识别
top_container_type | int | 最上层集装箱箱型
state | int | 扫描状态 0=未扫描 1=已扫描 2=扫描错误

## HighTierMsg 超高层检测（7层）
