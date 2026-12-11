cmake_minimum_required(VERSION 3.8)
project(cascade_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

find_package(builtin_interfaces REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/HandState.msg"
  "msg/HandStateArray.msg"
  "msg/SafetyState.msg"
  "msg/HandTrackStatus.msg"
  "msg/HandTrackStatusArray.msg"
  "msg/CubeState.msg"
  "msg/CubeStateArray.msg"

  DEPENDENCIES builtin_interfaces
    std_msgs
    geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)

ament_package()
