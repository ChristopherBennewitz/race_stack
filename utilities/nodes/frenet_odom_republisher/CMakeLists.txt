cmake_minimum_required(VERSION 3.8)
project(frenet_odom_republisher LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(f110_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

add_executable(frenet_odom_republisher_node src/frenet_odom_republisher_node.cpp)
target_compile_options(frenet_odom_republisher_node PRIVATE -Wall -Wextra)
ament_target_dependencies(frenet_odom_republisher_node rclcpp f110_msgs geometry_msgs nav_msgs tf2 tf2_ros)

install(TARGETS frenet_odom_republisher_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()
