cmake_minimum_required(VERSION 3.16)
project(franka_stream)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)

find_package(ament_cmake REQUIRED)
find_package(controller_interface REQUIRED)
find_package(franka_msgs REQUIRED)
find_package(franka_semantic_components REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(ruckig REQUIRED)
find_package(Eigen3 REQUIRED)

add_library(${PROJECT_NAME} SHARED src/cartesian_stream_controller.cpp)
target_include_directories(${PROJECT_NAME} PRIVATE ${EIGEN3_INCLUDE_DIRS})
target_link_libraries(${PROJECT_NAME} ruckig::ruckig)
if(NOT DEFINED ruckig_VERSION)
  set(ruckig_VERSION "unknown")
endif()
target_compile_definitions(${PROJECT_NAME} PRIVATE
  FRANKA_STREAM_RUCKIG_VERSION="${ruckig_VERSION}")
ament_target_dependencies(${PROJECT_NAME}
  controller_interface franka_msgs franka_semantic_components geometry_msgs
  pluginlib rclcpp rclcpp_lifecycle)
pluginlib_export_plugin_description_file(controller_interface plugin.xml)

install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION lib)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  enable_testing()
  find_package(Threads REQUIRED)
  add_executable(test_ruckig_failure_snapshot test/test_ruckig_failure_snapshot.cpp)
  target_link_libraries(test_ruckig_failure_snapshot ruckig::ruckig Threads::Threads)
  add_test(NAME ruckig_failure_snapshot COMMAND test_ruckig_failure_snapshot)
  add_executable(test_ruckig_policy test/test_ruckig_policy.cpp)
  target_link_libraries(test_ruckig_policy ruckig::ruckig Eigen3::Eigen)
  add_test(NAME ruckig_policy COMMAND test_ruckig_policy)
endif()

ament_package()
