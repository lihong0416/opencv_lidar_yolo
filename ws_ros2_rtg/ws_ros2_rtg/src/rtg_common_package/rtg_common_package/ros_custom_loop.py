from rclpy.node import Node


def run_ros_custom_loop(*nodes: Node, freq=0.04, spin_interval=0):
    import time
    from rtg_common_package.custom_ros_executor import CustomMultiThreadedExecutor
    # from rclpy.executors import MultiThreadedExecutor
    from py_common_package.system.freq_controller import FreqController

    freq_ctrl = FreqController(freq)
    executor = CustomMultiThreadedExecutor(num_threads=32, queue_size=64)
    # executor = MultiThreadedExecutor(32)
    timeout_sec = 0.000001
    spin_len = 0
    for node in nodes:
        executor.add_node(node)
        spin_len += len(node._timers)
        spin_len += len(node._subscriptions)
        spin_len += len(node._publishers)
        spin_len += len(node._services)

    if (spin_len - 1) * (spin_interval + timeout_sec) > freq:
        raise ValueError("Spin_once总时间大于设置频率")

    while True:
        freq_ctrl.update()
        for i in range(spin_len):
            executor.spin_once(timeout_sec=timeout_sec)
            time.sleep(spin_interval)
