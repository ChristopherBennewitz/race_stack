cmake_minimum_required(VERSION 3.8)
project(state_transforms LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

add_executable(carstate_node src/carstate_node.cpp)
ament_target_dependencies(carstate_node rclcpp geometry_msgs tf2 tf2_ros)

add_executable(basalt_to_ekf_node src/basalt_to_ekf_node.cpp)
ament_target_dependencies(basalt_to_ekf_node rclcpp nav_msgs sensor_msgs tf2 tf2_ros)

install(TARGETS carstate_node basalt_to_ekf_node DESTINATION lib/${PROJECT_NAME})

ament_package()
