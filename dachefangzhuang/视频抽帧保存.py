# -*- coding: utf-8 -*-
import os
import cv2


def save_video_frames(video_path,
                      output_dir,
                      save_every_n_frame=1,
                      start_sec=0,
                      end_sec=None,
                      enable_crop=False,
                      crop_x1=0,
                      crop_y1=0,
                      crop_x2=0,
                      crop_y2=0):

    print("当前脚本正在运行：save test version")
    print(f"video_path = {video_path}")
    print(f"output_dir = {output_dir}")
    print(f"enable_crop = {enable_crop}")

    if not os.path.isfile(video_path):
        print(f"视频不存在: {video_path}")
        return

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        print("无法获取视频 FPS，不能按时间截帧。")
        cap.release()
        return

    duration_sec = total_frames / fps

    if start_sec is None:
        start_sec = 0
    if start_sec < 0:
        start_sec = 0

    if end_sec is None or end_sec > duration_sec:
        end_sec = duration_sec

    if end_sec <= start_sec:
        print(f"时间范围无效：start_sec={start_sec}, end_sec={end_sec}")
        cap.release()
        return

    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps)

    if start_frame >= total_frames:
        print(f"开始时间超过视频总时长：start_sec={start_sec:.2f}s, 视频总时长={duration_sec:.2f}s")
        cap.release()
        return

    end_frame = min(end_frame, total_frames)

    print("视频信息：")
    print(f"总帧数: {total_frames}")
    print(f"FPS: {fps}")
    print(f"分辨率: {width} x {height}")
    print(f"视频总时长: {duration_sec:.2f} 秒")
    print("-" * 50)
    print(f"保存时间段: {start_sec:.2f}s ~ {end_sec:.2f}s")
    print(f"对应帧范围: {start_frame} ~ {end_frame - 1}")
    print(f"每隔 {save_every_n_frame} 帧保存一次")

    if enable_crop:
        # 防止裁剪区域越界
        crop_x1 = max(0, min(crop_x1, width))
        crop_y1 = max(0, min(crop_y1, height))
        crop_x2 = max(0, min(crop_x2, width))
        crop_y2 = max(0, min(crop_y2, height))

        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            print("裁剪区域无效，请检查 crop_x1, crop_y1, crop_x2, crop_y2")
            cap.release()
            return

        print("-" * 50)
        print(f"裁剪区域: x1={crop_x1}, y1={crop_y1}, x2={crop_x2}, y2={crop_y2}")
        print(f"裁剪后尺寸: {crop_x2 - crop_x1} x {crop_y2 - crop_y1}")

    print("-" * 50)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_idx = start_frame
    saved_count = 0

    while frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            print(f"读取失败，停止在 frame_idx={frame_idx}")
            break

        relative_idx = frame_idx - start_frame

        if relative_idx % save_every_n_frame == 0:
            current_sec = frame_idx / fps

            # 裁剪开关
            if enable_crop:
                frame = frame[crop_y1:crop_y2, crop_x1:crop_x2]

            save_name = f"frame_{frame_idx:06d}_{current_sec:.3f}s.jpg"
            save_path = os.path.join(output_dir, save_name)

            ok = cv2.imwrite(save_path, frame)
            if ok:
                saved_count += 1
                if saved_count % 50 == 0:
                    print(f"已成功保存 {saved_count} 张图片...")
            else:
                print(f"保存失败: {save_path}")

        frame_idx += 1

    cap.release()

    files = [f for f in os.listdir(output_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    print("-" * 50)
    print("处理完成！")
    print(f"实际读取帧数: {frame_idx - start_frame}")
    print(f"程序统计成功保存数: {saved_count}")
    print(f"文件夹中实际图片数量: {len(files)}")
    print(f"保存目录: {output_dir}")

    if len(files) > 0:
        print("前5张图片示例：")
        for f in files[:5]:
            print(f)
    else:
        print("文件夹里没有实际生成图片文件。")


if __name__ == "__main__":
    video_path = r"D:\zhenjue\dacefangzhuang\C19\C19_20260512_194000_20260512_200500.mp4"
    output_dir = r"D:\zhenjue_pro\dachefangzhuang\C19"

    save_every_n_frame = 60
    start_sec = 0
    end_sec = 6000

    # =========================
    # 裁剪开关
    # True = 裁剪
    # False = 不裁剪
    # =================
    # ========
    enable_crop = True

    # 2. 裁剪区域
    # C18: 700, 0, 2410, 1440
    # bucaijian :700, 0, 2560, 1440
    # C19: 150, 0, 1900, 1440
    # bucaijian:0, 0, 1900, 1440
    # C20: 250, 0, 1950, 1440
    # bucaijian:0, 0, 1950, 1440
    # C21: 680, 0, 2320, 1440
    # bucaijian:680, 0, 2560, 1440
    CROP_X1 = 0
    CROP_Y1 = 0
    CROP_X2 = 2100
    CROP_Y2 = 1440

    save_video_frames(
        video_path=video_path,
        output_dir=output_dir,
        save_every_n_frame=save_every_n_frame,
        start_sec=start_sec,
        end_sec=end_sec,
        enable_crop=enable_crop,
        crop_x1=CROP_X1,
        crop_y1=CROP_Y1,
        crop_x2=CROP_X2,
        crop_y2=CROP_Y2
    )