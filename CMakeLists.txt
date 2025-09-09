cmake_minimum_required(VERSION 3.15)
project(vlsm_project LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ======  默认关闭 GPU、打开 AVX512  ======
set(FAISS_ENABLE_GPU      OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_PYTHON   OFF CACHE BOOL "" FORCE)
set(FAISS_OPT_LEVEL       "avx512" CACHE STRING "" FORCE)

# 如果 Faiss 版本旧，没有 FAISS_OPT_LEVEL，就手动加 flag
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx512f -mfma")

# ======  加入 Faiss  ======
add_subdirectory(vendor/faiss)

# ======  你的库  ======
file(GLOB_RECURSE VLSM_SRCS CONFIGURE_DEPENDS src/*.cpp)
add_library(vlsm STATIC ${VLSM_SRCS})

target_include_directories(vlsm PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
target_link_libraries(vlsm PUBLIC faiss)

# ======  要测试的文件  ======
add_executable(test_buffer examples/test_buffer.cpp)
target_link_libraries(test_buffer PRIVATE vlsm)