import torch
import numpy as np
import copy
from algorithms_package.algorithms.lstm.model import LSTM
from scipy.ndimage import median_filter


class DLPredictor: # deep learning predictor
    def __init__(self, weight_path) -> None:
        self.max_size = 60
        self.buffer = []
        self.lstm = LSTM(1, 50, 2, 40, 'cuda')
        self.lstm.load_state_dict(torch.load(weight_path))
        self.lstm.eval()
        self.lstm.to('cuda')
        
    def moving_average(self):
        filtered_signal = np.convolve(np.array(self.buffer), np.ones(5)/5, 'same')
        return filtered_signal
    
    def predict(self, x, if_smooth=False):
        if len(self.buffer) < self.max_size:
            self.buffer.append(x)
        else:
            self.buffer = copy.deepcopy(self.buffer[1:]) + [x]
        if len(self.buffer) < self.max_size:
            return x
        else:
            if if_smooth:
                signal = self.moving_average()[20:]
            else:
                signal = median_filter(np.array(self.buffer), 20)[20:]
            x = torch.Tensor(signal).unsqueeze(0).unsqueeze(2).to('cuda')
            y = np.array(self.lstm(x).squeeze(0).detach().cpu())[-1]
            return y
    
    def predict_max(self, x, if_smooth=False, offset = 0):
        if len(self.buffer) < self.max_size:
            self.buffer.append(x)
        else:
            self.buffer = copy.deepcopy(self.buffer[1:]) + [x]
        if len(self.buffer) < self.max_size:
            return x
        else:
            if if_smooth:
                signal = self.moving_average()[20:]
            else:
                signal = median_filter(np.array(self.buffer), 20)[20:]
            x = torch.Tensor(signal).unsqueeze(0).unsqueeze(2).to('cuda')
            y = np.array(self.lstm(x).squeeze(0).detach().cpu())[30:]
            y -= offset
            return np.max(np.abs(y))
