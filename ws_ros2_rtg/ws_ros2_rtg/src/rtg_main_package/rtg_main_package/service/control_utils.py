import math
import numpy as np
from collections import deque
from rtg_common_package.data_objects.enums.api_enum import ApiMsgNameEnum
from rtg_common_package.data_objects.enums.rtg_enum import CtrlCommandEnum
from rtg_common_package.data_objects.api_msg import CmdSet
from rtg_common_package.event import RtgFeedBackEvent, Rtg_event_bus
from rtg_common_package.data_objects.api_msg import StackLandPosition


# Control algorithms related classes and functions
class PIDParameters:  # parameters for PID controller
    def __init__(self, kp, ki, kd, lower, upper):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.lower = lower
        self.upper = upper

class PIDController:  # PID controller
    def __init__(self, parameters: PIDParameters):
        self.parameters = parameters
        self.error = 0
        self.last_error = 0
        self.sum_error = 0

    def calculate_output(self, reference, feedback):  # calculate control signal
        self.error = reference - feedback
        self.sum_error += self.error
        u = 1.0 * self.parameters.kp * self.error + self.parameters.ki * self.sum_error + self.parameters.kd * (self.error - self.last_error)
        if u < self.parameters.lower:
            u = self.parameters.lower
        elif u > self.parameters.upper:
            u = self.parameters.upper
        self.last_error = self.error
        return u

    def reset(self):  # reset error, sum of error & error of error
        self.error = 0
        self.last_error = 0
        self.sum_error = 0

class PosPlanner:  # position planner for feedback control
    def __init__(self, v, a, start, end):
        self.V = v
        self.a = a
        self.v = self.V
        self.start = 0
        self.end = 0
        self.s = 0
        self.t = 0
        self.cur = 0
        self.start = start
        self.end = end
        self.s = abs(self.start - self.end)
        if (self.v ** 2)/self.a > self.s:
            self.v = math.sqrt(self.s * self.a)

    def reset(self):
        self.v = self.V
        self.start = 0
        self.end = 0
        self.s = 0
        self.t = 0
        self.cur = 0        

    def get_pos_from_zero(self):
        if abs(self.v) < 0.001:
            return self.s
        if self.t < self.v / self.a:
            t = self.t
            x0 = 0
            dx = 0.5 * self.a * (t ** 2)
            x = x0 + dx
        elif self.t < self.s / self.v:
            t = self.t - (self.v / self.a)
            x0 = (self.v ** 2) / self.a / 2
            dx = self.v * t
            x = x0 + dx
        elif self.t < self.s / self.v + self.v / self.a:
            t = self.t - (self.s / self.v)
            x0 = self.s - (self.v ** 2) / self.a / 2
            dx = self.v * t - self.a * (t ** 2) / 2
            x = x0 + dx
        else:
            x = self.s
        return x

    def step(self, t):
        self.t = t
        dx = self.get_pos_from_zero()
        if self.start < self.end:
            x = self.start + dx
        elif self.start == self.end:
            x = self.end
        else:
            x = self.start - dx
        return x
    
class VelPlanner:  # velocity planner
    def __init__(self, V, a, start, end):
        self.V = V
        self.a = a
        self.T = V/a
        self.start = start
        self.end = end
        self.s = abs(start-end)
        if (self.V**2) / self.a > self.s:
            self.V =  self.s/self.T
            self.a =  self.V / self.T
        print(self.V, self.a)

    def step(self, t):
        if t < self.V / self.a:
            dt = t
            v0 = 0
            dv = self.a * dt
            v = v0 + dv   
        elif t < self.s / self.V:
            v = self.V
        elif t < self.s / self.V + self.V / self.a:
            dt = t - (self.s / self.V)
            v0 = self.V
            dv = -self.a * dt
            v = v0 + dv
        else:
            v = 0.0
        if self.start > self.end:
            v = -v
        return v   

# communication related functions    
def set_trolley_velocity(source, value):
    Rtg_event_bus.send(RtgFeedBackEvent(source=source, msg_type=ApiMsgNameEnum.CT001,
                                        data = [CmdSet(cmd=CtrlCommandEnum.TROLLEY_VEL.value, value=float(value))]
                                        ))    

def set_hoist_velocity(source, value, command):
    Rtg_event_bus.send(RtgFeedBackEvent(source=source, msg_type=ApiMsgNameEnum.CT001,
                                        data = [CmdSet(cmd=CtrlCommandEnum.HOIST_VEL.value, value=float(value)),
                                                CmdSet(cmd=CtrlCommandEnum.HOIST_CMD.value, value=int(command))]
                                        ))

def set_gantry_velocity(source, vl, vr):
    Rtg_event_bus.send(RtgFeedBackEvent(source=source, msg_type=ApiMsgNameEnum.CT001,
                                        data = [
                                            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_1.value, value=float(vl)),
                                            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_2.value, value=float(vl)),
                                            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_3.value, value=float(vr)),
                                            CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_4.value, value=float(vr))
                                            ]
                                        ))

def start_spreader_action(source, direction):
    Rtg_event_bus.send(RtgFeedBackEvent(source=source, msg_type=ApiMsgNameEnum.CT001,
                                        data = [CmdSet(cmd=CtrlCommandEnum.SPREADER_ACTION.value, value=int(1+10*direction))]
                                        ))

def stop_spreader_action(source, direction):
    Rtg_event_bus.send(RtgFeedBackEvent(source=source, msg_type=ApiMsgNameEnum.CT001,
                                        data = [CmdSet(cmd=CtrlCommandEnum.SPREADER_ACTION.value, value=int(10*direction))]
                                        ))

def set_skew_pos(source, target_pos):
    Rtg_event_bus.send(RtgFeedBackEvent(source=source, msg_type=ApiMsgNameEnum.CT001,
                                        data = [CmdSet(cmd=CtrlCommandEnum.SKEW_TARGET_POS.value, value=int(target_pos))]
                                        ))

def set_gantry_tension(source, value:int):
    Rtg_event_bus.send(RtgFeedBackEvent(source=source, msg_type=ApiMsgNameEnum.CT001,
                                        data = [CmdSet(cmd=CtrlCommandEnum.GANTRY_TENSION_CMD.value, value=value)]
                                        ))
def stop_all(source):
    Rtg_event_bus.send(RtgFeedBackEvent(source=source, msg_type=ApiMsgNameEnum.CT001,
                                            data= [
                                                CmdSet(cmd=CtrlCommandEnum.HOIST_VEL.value, value=0.0),
                                                CmdSet(cmd=CtrlCommandEnum.HOIST_CMD.value, value=0),
                                                CmdSet(cmd=CtrlCommandEnum.TROLLEY_VEL.value, value=0.0),
                                                CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_1.value, value=0.0),
                                                CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_2.value, value=0.0),
                                                CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_3.value, value=0.0),
                                                CmdSet(cmd=CtrlCommandEnum.GANTRY_VEL_4.value, value=0.0),
                                                CmdSet(cmd=CtrlCommandEnum.SKEW_TARGET_POS.value, value=0),
                                                CmdSet(cmd=CtrlCommandEnum.GANTRY_TENSION_CMD.value, value=0)
                                                ]
                                            ))

def reset_plc_gantry_pos(source, ):
    Rtg_event_bus.send(RtgFeedBackEvent(source=source, msg_type=ApiMsgNameEnum.CT001,
                                        data = [CmdSet(cmd=CtrlCommandEnum.RESET_GANTRY_POS.value, value=int(1))]
                                        ))    

#other utilities
def find_nearest_pos(l, x):
    res = 1e10
    for i in l:
        if abs(i-x) < abs(res-x):
            res = i
    return res

def calc_anti_sway_profile(s, T):
    a = s/(T**2)
    v = a*T
    if a <= 0.3 and v<= 1.16:
        return v, a
    elif a > 0.3:
        a = 0.3
        v = min(1.16, a*T)
        a = v/T
        return v, a
    elif v > 1.16:
        v = 1.16
        a = min(v/T, 0.3)
        v = a*T
        return v, a
    else:
        return v, a