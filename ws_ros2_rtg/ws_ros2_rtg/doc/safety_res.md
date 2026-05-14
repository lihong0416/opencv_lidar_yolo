# VI015.spreader_container_posture_exception
吊具下集装箱姿态异常（防异常吊起），对应工况为
1、plc反馈吊具未闭锁（unlock），且plc吊具重量>1t（spreader_weight）
2、plc反馈吊具未闭锁（unlock），起升高于当前排位置高度+0.3m（bayprofile），且吊具识别节点反馈吊具带箱（spreader）
3、吊具姿态反馈左右旋吊具>5°，左右前后倾转>3°