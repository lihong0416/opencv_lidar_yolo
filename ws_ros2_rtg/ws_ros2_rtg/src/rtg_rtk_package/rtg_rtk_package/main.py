from .ros2.rtk_node_manager import RtkNodeManager

def main(args = None):
    node_manager: RtkNodeManager = RtkNodeManager()

    try:
        node_manager.run_all(args)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")

if __name__ == '__main__':
    main()
