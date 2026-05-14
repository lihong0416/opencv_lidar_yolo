from .ros2.imu_node_manager import ImuNodeManager

def main(args = None):
    node_manager: ImuNodeManager = ImuNodeManager()

    try:
        node_manager.run_all(args)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")

if __name__ == '__main__':
    main()
