第一阶段工作：
1、梳理集卡检测/人员检测存图实现，需要修改图片路径
2、人员检测存图保留进入检测区域 / 离开检测区域两张（新的做覆盖）

# 系统监控节点
rtg_monitor_package

## 定时清理日志
/data/rtg_pic/ 保留近30天的（天数可修改）
TODO: 图片日志上层目录修改为日期命名
监控硬盘容量，上报故障 notice： 写入失败不影响功能运行，

## 消息查看界面
web界面显示最新一条消息 (对于json消息要展开)
1、节点通讯 (algl interface)
2、心跳是否在500ms内 TODO: 增加心跳
3、主控通讯 (MC** / VI** / CT**)

## 关键可视化查看界面
debug save image
1、stack_land: c4/c5/c6/c7
2、person_detect: 
····