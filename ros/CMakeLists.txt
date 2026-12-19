cmake_minimum_required(VERSION 3.22)
project(lcf_ros LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(lcf_core REQUIRED)
set(DEPENDENCIES cv_bridge geometry_msgs message_filters rclcpp sensor_msgs tf2_eigen tf2_ros
    visualization_msgs)
foreach(dependency ${DEPENDENCIES})
  find_package(${dependency} REQUIRED)
endforeach()

foreach(node kitti_player fusion_node)
  add_executable(${node} src/${node}.cpp)
  target_link_libraries(${node} lcf_core::lcf_core)
  ament_target_dependencies(${node} ${DEPENDENCIES})
endforeach()

install(TARGETS kitti_player fusion_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch rviz DESTINATION share/${PROJECT_NAME})
ament_package()
