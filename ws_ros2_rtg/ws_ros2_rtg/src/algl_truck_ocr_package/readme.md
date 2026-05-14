# config
算法使用传感器配置  rtg_dao_package.entity.AlgorithmServiceConfig

# input
plc data: MC101 （校验高度信息）
TruckDetectMsg 集卡检测信息
    self.has_truck = msg.has_truck # 
    self.truck_direction = msg.truck_direction.result
    self.truck_load_state = msg.truck_load_state.result
    self.container_pos = list(msg.container_pos)

# 计算逻辑
需要做的开发工作，truck ocr package中，
拆分一下集装箱类别检测、车顶号识别、集装箱箱号识别的实现
其中车顶号，使用 truck detect中车头区域的crop （c8/9/22）
集装箱箱号识别优化检测频率

## 集装箱分类
* 如果识别到车道有集卡且带箱，进行推理 c38 -> cntr_cls_detector 
  车道有集卡 has_truck == True
  集卡带箱状态字段 load_state in ["100", "001", "010", "101", "111", "121"]: # 如果集卡带箱 100=前20尺 001=后20尺 010=中20尺 111=大箱40尺 121=大箱45尺 101=双箱
* 模型结果字段 DC普通集装箱, RC冷藏箱, OT开顶集装箱, TK罐箱, FR框架箱, FC平板集装箱
  如果非普通箱识别置信度<0.8时, 识别结果强制为普通箱, 暂时按识别到结果上传
* 上传结果 字段 0=普通箱 1=冷藏箱 4=开顶箱 3=罐箱 5=框架箱 2=危险品箱 6=散货箱 99=其他

## 集卡车顶号识别
* 如果车道上有集卡 c8/9/22 -> 集卡车头区域crop -> 进行集卡车顶号识别 
先去c22的，没有再取c8/9中置信度较高的一个

# Output
RecognizeResult/truck_id # 集卡车号
RecognizeResult/container_type # 集装箱类型