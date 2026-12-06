cmake_minimum_required(VERSION 3.8)
project(imu_to_base LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

add_executable(imu_to_base_node src/imu_to_base_node.cpp)
target_compile_options(imu_to_base_node PRIVATE -Wall -Wextra)
ament_target_dependencies(imu_to_base_node rclcpp sensor_msgs geometry_msgs tf2 tf2_ros)

install(TARGETS imu_to_base_node DESTINATION lib/${PROJECT_NAME})

ament_package()
