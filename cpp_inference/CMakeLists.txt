cmake_minimum_required(VERSION 3.14)
project(OpenPCDet_Inference)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

find_package(Torch REQUIRED)
find_package(OpenCV REQUIRED)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${TORCH_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

add_library(pcdet_inference SHARED
    src/calibration.cpp
    src/inference_engine.cpp
)

target_link_libraries(pcdet_inference
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBRARIES}
)

add_executable(test_inference src/main.cpp)
target_link_libraries(test_inference
    pcdet_inference
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBRARIES}
)

if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /O2")
else()
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -march=native")
endif()
