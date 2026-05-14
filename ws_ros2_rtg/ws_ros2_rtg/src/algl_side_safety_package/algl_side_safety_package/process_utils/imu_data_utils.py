import os
import time
from collections import deque
import numpy as np
from scipy.signal import find_peaks
from scipy.fft import rfft, rfftfreq
import matplotlib.pyplot as plt


def current_signal_status(pitch_signal: np.ndarray, roll_signal: np.ndarray, time):
    '''
        计算当前pitch和roll信号的主要周期和幅值
    '''

    # 假设采样时间间隔 Δt（平均值）
    dt = 0.02
    n = len(pitch_signal)

    pitch_mean_val = np.mean(pitch_signal)
    pitch_amplitude = (np.max(pitch_signal) - np.min(pitch_signal)) / 2

    # === 1. 计算FFT ===
    pitch_yf = rfft(pitch_signal - np.mean(pitch_signal))  # 去掉直流分量
    pitch_xf = rfftfreq(n, dt)

    # === 2. 找主频率（幅值最大处） ===
    pitch_amp_spectrum = np.abs(np.array(pitch_yf))
    pitch_main_freq = pitch_xf[np.argmax(pitch_amp_spectrum[1:]) + 1]  # 跳过直流分量
    pitch_period_fft = 1 / pitch_main_freq if pitch_main_freq > 0 else np.nan

    # === 3. FFT振幅 ===
    pitch_main_amplitude = pitch_amp_spectrum[np.argmax(pitch_amp_spectrum[1:]) + 1] / n * 2

    roll_mean_val = np.mean(roll_signal)
    roll_amplitude = (np.max(roll_signal) - np.min(roll_signal)) / 2

    # === 1. 计算FFT ===
    roll_yf = rfft(roll_signal - np.mean(roll_signal))  # 去掉直流分量
    roll_xf = rfftfreq(n, dt)

    # === 2. 找主频率（幅值最大处） ===
    roll_amp_spectrum = np.abs(np.array(roll_yf))
    roll_main_freq = roll_xf[np.argmax(roll_amp_spectrum[1:]) + 1]  # 跳过直流分量
    roll_period_fft = 1 / roll_main_freq if roll_main_freq > 0 else np.nan

    # === 3. FFT振幅 ===
    roll_main_amplitude = roll_amp_spectrum[np.argmax(roll_amp_spectrum[1:]) + 1] / n * 2

    return pitch_period_fft, pitch_main_amplitude, pitch_mean_val, roll_period_fft, roll_main_amplitude, roll_mean_val

def inormal_detection(pitch_value, roll_value, pitch_main_amplitude, pitch_mean_val, roll_main_amplitude, roll_mean_val, check_mode):
    '''
        根据当前值和主要周期幅值判断是否异常
    '''
    # TODO config 
    check_mode_params =  {
        "normal_smash":{
            "p1": 0.8,
            "ratio_delta": 1.5,
            "p2": 0.5,
            "r2": 0.5
        },
        "cntr_smash": {
            "p1": 0.8,
            "ratio_delta": 1.5,
            "p2": 0.4,
            "r2": 0.3
        },
        "board_smash": {
            "p1": 0.8,
            "ratio_delta": 1.5,
            "p2": 0.5,
            "r2": 0.5
        }
    }
    pitch_delta = abs(pitch_value-pitch_mean_val)
    pitch_ratio = pitch_delta/pitch_main_amplitude

    roll_delta = abs(roll_value-roll_mean_val)
    roll_ratio = roll_delta/roll_main_amplitude

    if pitch_delta>check_mode_params[check_mode]["p1"] and pitch_ratio>roll_ratio+check_mode_params[check_mode]["ratio_delta"]:
        #print(pitch_delta,pitch_ratio,roll_delta,roll_ratio)
        return True
    
    if pitch_delta>check_mode_params[check_mode]["p2"] or roll_delta>check_mode_params[check_mode]["r2"]:
        return True
    
    return False

def save_debug_fig(time_stamps: np.ndarray, pitch_signal: np.ndarray, roll_signal: np.ndarray, hoist_heights: np.ndarray, save_root='./debug_img_save', ):
    # 创建包含三个子图的画板
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
    # 第一个子图：pitch信号
    ax1.plot(time_stamps, pitch_signal, label='Pitch Signal', color='blue', linewidth=2)
    ax1.set_ylabel('Pitch (deg)')
    ax1.set_title('Pitch Angle')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 第二个子图：roll信号
    ax2.plot(time_stamps, roll_signal, label='Roll Signal', color='red', linewidth=2)
    ax2.set_ylabel('Roll (deg)')
    ax2.set_title('Roll Angle')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 第三个子图：高度信号
    ax3.plot(time_stamps, hoist_heights, label='Hoist Height', color='green', linewidth=2)
    ax3.set_ylabel('Height')
    ax3.set_xlabel('Time (s)')
    ax3.set_title('Hoist Height')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图像
    plt.savefig('./debug_img_save/imu_anti_smash_check.png', dpi=300, bbox_inches='tight')
    
    # 清空画板
    plt.clf()  # 清除当前图形
    plt.close('all')  # 关闭图形释放内存

def save_debug_data(time_stamps: np.ndarray, pitch_signal: np.ndarray, roll_signal: np.ndarray, hoist_heights: np.ndarray, save_root='./debug_img_save', ):
    time_str = str(time.strftime("%m_%d_%H_%M_%S_")) + str(time.time_ns())[10:12] 
    save_dir = os.path.join(save_root, "board_smash_imu", time_str)
    # print(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, 'time_stamps'), time_stamps)
    np.save(os.path.join(save_dir, 'pitch_signal'), pitch_signal)
    np.save(os.path.join(save_dir, 'roll_signal'), roll_signal)
    np.save(os.path.join(save_dir, 'hoist_heights'), hoist_heights)

class ImuSampleData(object):
    def __init__(self, perid_len: int = 750):        
        self.time_stamps: deque[float] = deque(maxlen=750)
        self.pitch_degs: deque[float] = deque(maxlen=750)
        self.roll_degs: deque[float] = deque(maxlen=750)
        self.hoist_height: deque[float] = deque(maxlen=750)

    def update(self, time_stamp: float, pitch_deg: float, roll_deg: float, hoist_height: float):
        self.time_stamps.append(time_stamp)
        self.pitch_degs.append(pitch_deg)
        self.roll_degs.append(roll_deg)
        self.hoist_height.append(hoist_height)

    def refresh(self, ):
        self.time_stamps: deque[float] = deque(maxlen=750)
        self.pitch_degs: deque[float] = deque(maxlen=750)
        self.roll_degs: deque[float] = deque(maxlen=750)
        self.hoist_height: deque[float] = deque(maxlen=750)
