###  单点激光
self.plc_info.laser*_height 1-8  单位mm
self.plc_info.laser*_fault 1-8   为True说明触发故障
单点激光顺序
   7          6
8 +-----------+ 5
  |           |
1 +-----------+ 4
  2           3


逻辑：堆场中 plc_info.trolley_pos > 1.5
     非首层箱 plc_info.hoist_height > 4.5  
     有吊具着箱信号 plc_info.spreader_landed == True
     可以判断是否叠箱偏

### 当前情况说明
模型一：叠箱时使用关键点检测识别下层箱箱角，
模型二：抓箱时使用目标检测识别抓箱箱角 / 开底时检测箱角线角点

模型数据场景问题：
1、多层箱时识别为更下层箱
2、抓箱时箱角只露出一部分箱角的
3、夜间识别效果 or 遮挡识别效果

逻辑层面问题：
1、开底时箱角线结果筛选， 1/6排，40/双20/45尺贝，两侧贝位，
2、处理性能or更新频率
3、新增模型预测
4、判断叠箱偏状态（重要）

进行中工作
1、裁剪无关区域
2、旋转角度一致
3、数据筛选 / 不同模型效果测试，
# 


# 不同设备要修改的参数
1、相机参数 self.camera_matrix / self.dist_coeffs
2、判断置信度/检测范围      
             if score > 0.85:
                    if self.cam2pos[cam] == 'LU' or self.cam2pos[cam] == 'LD':
                        if oxywh[0] > 700 and 300< oxywh[1] < 800:
                            target = oxywh[:2]
                    elif self.cam2pos[cam] == 'RU' or self.cam2pos[cam] == 'RD':
                        if oxywh[0] < 1200 and 300< oxywh[1] < 800:
                            target = oxywh[:2]

# algl_service_config
name, service_id, device_topic_id
algl_stack_land_detect, 7, [id15, id16, id17, id18]

# input: 
      吊具四角相机 // C4/C5/C6/C7 - 15/16/17/18
      堆场扫描（暂时空着）

# 处理逻辑：
      在堆场区域的时候，靠近着箱高度时，检测箱角线与集装箱箱角，到标准位置中心的像素坐标，
      需要用位置逻辑判断是不是要放的区域（至少三个成直角），如果没有检测到用inf，

# output: 
      msg
      has_corner # 识别到箱角（>3个）
      corner_LU [] # 箱角左上坐标（x，y）
      corner_LD [] # 箱角左下坐标（x，y）
      corner_RU [] # 箱角右上坐标（x，y）
      corner_RD [] # 箱角右下坐标（x，y）
      has_line   # 识别到箱角线（>3个）
      line_LU [] # 箱角线左上坐标（x，y）
      line_LD [] # 箱角线左下坐标（x，y）
      line_RU [] # 箱角线右上坐标（x，y）
      line_RD [] # 箱角线右下坐标（x，y）
      bool land_erro   # 判断发生着箱偏
      int32 laser_info # 0 -- NG ; 1 -- OK ; -1 -- 不检测