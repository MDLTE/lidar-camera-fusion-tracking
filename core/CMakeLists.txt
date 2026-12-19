cmake_minimum_required(VERSION 3.22)
project(lcf_core VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Remember where ONNX Runtime is after installing: it may be outside the paths
# that the system linker searches.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# ONNX Runtime is distributed as a plain tarball, without a system package.
set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "ONNX Runtime install prefix")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS ${ONNXRUNTIME_ROOT}/include REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib REQUIRED)

add_library(lcf_core SHARED
  src/association.cpp
  src/calibration.cpp
  src/detector.cpp
  src/fusion.cpp
  src/kitti.cpp
  src/projection.cpp
  src/tracker.cpp
  src/visualization.cpp)
target_include_directories(lcf_core
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(lcf_core
  PUBLIC Eigen3::Eigen ${OpenCV_LIBS}
  PRIVATE ${ONNXRUNTIME_LIBRARY})
target_compile_options(lcf_core PRIVATE -Wall -Wextra -Wpedantic)

foreach(app project_cloud run_sequence)
  add_executable(${app} apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE lcf_core)
  target_compile_options(${app} PRIVATE -Wall -Wextra -Wpedantic)
endforeach()

install(TARGETS lcf_core EXPORT lcf_coreTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(TARGETS project_cloud run_sequence RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES package.xml DESTINATION ${CMAKE_INSTALL_DATADIR}/lcf_core)
install(EXPORT lcf_coreTargets NAMESPACE lcf_core::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/lcf_core)
configure_package_config_file(cmake/lcf_coreConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/lcf_coreConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/lcf_core)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/lcf_coreConfig.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/lcf_core)

include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED)
  include(GoogleTest)
  add_executable(core_tests
    test/test_association.cpp
    test/test_fusion.cpp
    test/test_kitti.cpp
    test/test_tracker.cpp)
  target_link_libraries(core_tests PRIVATE lcf_core GTest::gtest_main)
  gtest_discover_tests(core_tests)
endif()
