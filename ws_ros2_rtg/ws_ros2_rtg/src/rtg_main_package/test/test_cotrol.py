from rtg_main_package.service.control_utils import *
import time


def test_move_hoist(v_max=1.0, target=15.0):
    planner = PosPlanner(v=v_max, a=0.11)
    controller_param = PIDParameters(kp=0.5, ki=0, kd=0, lower=-1, upper=1)
    controller = PIDController(controller_param)
    start = 0.5
    planner.set(start, target)

    t0, t = time.time(), 0 
    pre_time = t0
    while True:
        t = time.time() - t0

        # exit conditions
        if t > 30:
            break

        # control step
        tik = time.time()
        
        pos_ref = planner.step(t)
        vel_ref = float(controller.calculate_output(pos_ref,5))
        # Rtg_event_bus.send(RtgFeedBackEvent(source=self, msg_type=ApiMsgNameEnum.CT001, 
        #                    data=[CmdSet(cmd=CtrlCommandEnum.HOIST_VEL.value, value=vel_ref)]))
        tok = time.time() - tik
        if tok > 0.1 or abs(tik-pre_time)>0.1:
            print(f't:{tik:.2f} , pretime:{pre_time}, cal+send cost {tok}, ref:{vel_ref:.3f}, ')
        pre_time = tik
        time.sleep(0.05)
