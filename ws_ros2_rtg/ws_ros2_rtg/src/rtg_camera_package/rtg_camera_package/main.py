from .ros2.camera_node_manager import CameraNodeManager

def main(args = None):
    node_manager: CameraNodeManager = CameraNodeManager()

    try:
        node_manager.run_all(args)
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down nodes...")

if __name__ == '__main__':
    main()
