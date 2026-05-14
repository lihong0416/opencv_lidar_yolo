import time

# class FreqController():
#     def __init__(self, freq: float = 0.01) -> None:
#         self.freq: float = freq
#         self.lt: float = 0
#         self.nt: float = 0
#         self.dt: float = 0

#     def update(self):
#         if self.lt == 0:
#             self.lt = time.perf_counter()
#             return

#         self.nt = time.perf_counter()
#         dt = self.nt - self.lt

#         if not (dt < self.freq):
#             # print(f"no sleep: {dt}")
#             self.dt = dt
#             self.lt = time.perf_counter()
#             return

#         time.sleep(self.freq - dt)
#         bef_lt = self.lt
#         self.lt = time.perf_counter()
#         self.dt = self.lt - bef_lt

class FreqController:
    def __init__(self, freq: float = 0.01) -> None:
        self.freq: float = freq
        self._next_t = None

    def update(self):
        now = time.perf_counter()
        if self._next_t is None:
            self._next_t = now + self.freq
            return

        sleep_dur = self._next_t - now
        if sleep_dur > 0:
            time.sleep(sleep_dur)
        else:
            pass # TODO: do something when timeout
        # else:
        #     print(f"overrun: {-sleep_dur:.4f} s")
        self._next_t += self.freq