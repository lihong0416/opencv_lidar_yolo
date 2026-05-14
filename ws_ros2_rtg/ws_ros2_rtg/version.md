### 0722 
与主控通讯新增车板防压、防打保龄停止位修改为停止/减速

anti_truck_board_smash | int |   车板防砸（压导板、超出车板放箱范围） 1=检测到安全风险 0=无

stack_container_collision_bay_stop: int
"""
吊具与箱区内相邻贝集装箱距离过近，需要停止
0=无， 1=往左停止， 2=往右停止， 3=两侧停止
"""

stack_container_collision_bay_limit: int
"""
吊具与箱区内相邻贝集装箱距离过近，需要限速
0=无， 1=往左限速， 2=往右限速， 3=两侧限速
"""

stack_container_collision_row_stop: int
"""
吊具与箱区内相邻排集装箱距离过近，需要停止
0=无， 1=往左停止， 2=往右停止， 3=两侧停止
"""

stack_container_collision_row_limit: int
"""
吊具与箱区内相邻排集装箱距离过近，需要限速
0=无， 1=往左限速， 2=往右限速， 3=两侧限速
"""

内部新加字段
stack_land_pos  堆场叠箱偏状态 land_erro 、新增系统状态 trust_state
spreaderposmsg  定位是否可用状态 trust_state
gantryposmsg    定位是否可用状态 trust_state
