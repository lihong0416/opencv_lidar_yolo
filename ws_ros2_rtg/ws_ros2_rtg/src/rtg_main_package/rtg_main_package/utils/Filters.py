from abc import abstractmethod
from collections import deque

class Filter:
    def __init__(self):
        pass

    @abstractmethod
    def __call__(self, value):
        pass

class MedianFilter(Filter):
    def __init__(self, window_len):
        self.window = deque(maxlen=window_len)

    def __call__(self, value):
        self.window.append(value)
        return sorted(self.window)[len(self.window)//2]
    
class AverageFilter(Filter):
    def __init__(self, window_len):
        self.window = deque(maxlen=window_len)

    def __call__(self, value):
        self.window.append(value)
        return sum(self.window) / len(self.window)
    
class LowPassFilter(Filter):
    def __init__(self, alpha):
        self.y = None
        self.alpha = alpha

    def __call__(self, x):
        self.y = x if self.y is None else self.alpha * self.y + (1-self.alpha) * x
        return self.y

class KalmanFilter(Filter):
    def __init__(self, A, B):
        self.A = A
        self.B = B

    def predict(self):
        ...
    
    def correct(self):
        ...
    
    def __call__(self, x):
        ...