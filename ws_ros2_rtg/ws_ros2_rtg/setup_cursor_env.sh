#!/bin/bash
# Cursor Python Environment Setup Script

# Source ROS2 environment
source /opt/ros/humble/setup.bash

# Source workspace
source /home/dnt/ws_ros2_rtg/install/setup.bash

# Set Python path for ROS2 packages
export PYTHONPATH="/home/dnt/ws_ros2_rtg/install/sensor_device_interfaces/local/lib/python3.10/dist-packages:/home/dnt/ws_ros2_rtg/build/rtg_main_package:/home/dnt/ws_ros2_rtg/install/rtg_main_package/lib/python3.10/site-packages:/home/dnt/ws_ros2_rtg/build/rtg_dao_package:/home/dnt/ws_ros2_rtg/install/rtg_dao_package/lib/python3.10/site-packages:/home/dnt/ws_ros2_rtg/build/rtg_common_package:/home/dnt/ws_ros2_rtg/install/rtg_common_package/lib/python3.10/site-packages:/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages:$PYTHONPATH"

echo "ROS2 and Python environment configured for Cursor"
echo "Python path: $PYTHONPATH"
