cmake_minimum_required(VERSION 3.8)
project(rtg_algorithm_interfaces)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)

find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_device_interfaces REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ExampleMsg.msg"
  "srv/ExampleSrv.srv"
  "msg/ExecStatusMsg.msg"
  "msg/SpreaderPosMsg.msg"
  "msg/GantryPosMsg.msg"
  "msg/SafetyDetectMsg.msg"
  "msg/SafetyResObj.msg"
  "msg/SpreaderCntrHeight.msg"
  "msg/StackLandDetMsg.msg"
  "msg/ContainerPos.msg"
  "msg/RecognizeResult.msg"
  "msg/TruckDetectMsg.msg"
  "msg/ImageData.msg"
  "msg/TruckOcrMsg.msg"
  "msg/SlotScanMsg.msg"
  "msg/BayScanMsg.msg"
  "msg/PickContainerMsg.msg"
  "msg/TruckLandPos.msg"
  "msg/SideSafetyMsg.msg"
  "msg/GuidTask.msg"
  "msg/GuidRes.msg"
  "msg/AnyMsg.msg"
  "msg/DataSyncMsg.msg"
  "msg/VisionSafetyState.msg"
  "msg/ViStateMsg.msg"
  "msg/RtgExceptionMsg.msg"
  "msg/NodeHeartbeatMsg.msg"
  "msg/AntiSmashMsg.msg"
  "msg/GantryVisionTriggerMsg.msg"
  "msg/SpreaderCollisionMsg.msg"
  "msg/StackLandLaserDetMsg.msg"
  "msg/StackLandLaserDetObj.msg"
  "msg/ActionHeartbeat.msg"
  "msg/ActionFeedbackResult.msg"
  "msg/ActionRequestDevice.msg"
  "msg/FixedFrameId.msg"
  "msg/FixedImage720p.msg"
  "msg/FixedImage1080p.msg"
  "msg/FixedImage1440p.msg"
  "msg/FixedImage2160p.msg"
  "srv/FixedImage720pSrv.srv"
  "srv/FixedImage1080pSrv.srv"
  "srv/FixedImage1440pSrv.srv"
  "srv/FixedImage2160pSrv.srv"
  "action/StreamAction.action"
  "msg/TaskInfoMsg.msg"
  "msg/ResetScanRes.msg"
  DEPENDENCIES sensor_msgs std_msgs sensor_device_interfaces
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
