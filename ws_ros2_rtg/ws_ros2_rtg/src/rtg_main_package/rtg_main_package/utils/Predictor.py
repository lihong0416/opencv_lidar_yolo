import numpy as np
from numpy.fft import fft, fftshift
from rtg_common_package.custom_exception import RtgWorkFlowException
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum

class SinePredictor:
    def __init__(self, Fs):
        self.Fs = Fs

    def predict(self, y, l=-1):
        # basic parameters
        N = len(y)
        t = np.linspace(0, N/self.Fs, N)
        Y = np.array(y) 

        # frequency calculation through fft
        if l < 0:
            spectrum = np.abs(fftshift(fft(Y)))
            spectrum[N // 2] = 0
            omega = abs(np.argmax(spectrum) - N / 2) * (2 * np.pi) * (self.Fs / N)
        else:
            omega = 2*np.pi*np.sqrt(l/9.81)

        # data stacking
        x1 = np.cos(omega * t)
        x2 = np.sin(omega * t)
        x3 = np.ones(x1.shape)
        X = np.array([x1,x2,x3])

        # least square method
        theta = np.linalg.inv(X @ X.T) @ (X @ Y)
        psi = np.arctan(theta[0] / theta[1])
        A = np.sqrt(theta[0]**2 + theta[1]**2)
        if abs(np.sin(psi)) > 0.01:
            A *= np.sign(theta[0]/np.sin(psi))
        else:
            A *= np.sign(theta[1]/np.cos(psi))
        b = theta[2] 

        # exception
        if np.isnan(A) or np.isnan(psi):
            raise RtgWorkFlowException('detection fault', err_code=ExceptionCodeEnum.E127.value)

        return A, omega, psi, b
    
class LinearPredictor:
    def __init__(self, buffer_size=3):
        self.buffer_size = buffer_size
        self.buffer = [[0 for i in range(buffer_size)] for j in range(2)]
        self.counter = 0
        
    def updata(self, new_x, new_y):
        self.buffer[0][self.counter] = new_x
        self.buffer[1][self.counter] = new_y
        self.counter = (self.counter + 1) % self.buffer_size
        
    def fit(self):
        X = np.array(self.buffer[0])
        Y = np.array(self.buffer[1])
        a1 = np.sum(X*X)
        a2 = np.sum(X)
        a3 = np.sum(X*Y)
        a4 = np.sum(X)
        a5 = self.buffer_size
        a6 = np.sum(Y)
        k = (a3*a5 - a2*a6) / (a1*a5 - a2*a4)
        b = (a1*a6 - a3*a4) / (a1*a5 - a2*a4)
        return k, b
    
    def predict(self, new_x, new_y, dx):
        self.updata(new_x, new_y)
        if 0 in self.buffer[0]:
            return new_y
        k, b = self.fit()
        x = new_x + dx
        y_pred = k * x + b
        return y_pred