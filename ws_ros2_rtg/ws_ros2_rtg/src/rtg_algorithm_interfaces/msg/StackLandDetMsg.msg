std_msgs/Header header
bool has_corner # 抓箱箱角/叠箱下层箱箱角
int32[] corner_lu
int32[] corner_ld
int32[] corner_ru
int32[] corner_rd
bool has_line # 箱角线角点
int32[] line_lu
int32[] line_ld
int32[] line_ru
int32[] line_rd
# int32[] corner_lu_pred
# int32[] corner_ld_pred
# int32[] corner_ru_pred
# int32[] corner_rd_pred
# int32[] line_lu_pred
# int32[] line_ld_pred
# int32[] line_ru_pred
# int32[] line_rd_pred
int32 vision_land_fault   # 判断发生开底偏差 0-ok | 1-开底偏 | 2-叠箱偏
int32 laser_info # 0 -- NG ; 1 -- OK ; -1 -- 不检测