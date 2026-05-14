# 动态ROI纯算法基线

包含3个脚本：

1. `01_annotate_template.py`
   - 手工点击黄色线，生成模板曲线或标定样本曲线 JSON
2. `02_fit_sensor_mapping.py`
   - 用模板 + 标定样本 + 传感器参数拟合控制点偏移映射
3. `03_runtime_track_curve.py`
   - 视频/图像序列实时跟踪黄色曲线

## 推荐流程

### A. 每个相机先单独做
- C22 一套模板 + 一套映射
- C23 一套模板 + 一套映射

### B. 初始标定最少做法
- 模板帧：1 张（标准姿态）
- 标定样本：8 组里选 6 组做拟合，2 组做验证
- 每一组至少选 1 张最清晰的帧做手工线标注

### C. CSV格式
`02_fit_sensor_mapping.py` 的 CSV:

```csv
image_path,annotation_json,offset_mm,angle_val,agss1,agss2
/path/to/c22_0001.png,/path/to/c22_0001.json,21,0.0002380952,876,880
/path/to/c22_0002.png,/path/to/c22_0002.json,40,0.0033333394,838,872
```

`03_runtime_track_curve.py` 的日志 CSV:

```csv
frame_idx,offset_mm,angle_val,agss1,agss2
0,21,0.0002380952,876,880
1,40,0.0033333394,838,872
```

## 依赖

```bash
pip install numpy pandas opencv-python scipy
```
