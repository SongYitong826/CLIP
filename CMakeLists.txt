cmake_minimum_required(VERSION 3.15)
project(vlsm_project LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 让 faiss 编译成静态库，默认关闭 GPU/AVX512 等可按需开启
option(FAISS_ENABLE_GPU       "Build faiss with GPU" OFF)
option(FAISS_ENABLE_PYTHON    "Build faiss python"   OFF)

# 加入 faiss 子目录（会生成 faiss 静态库）
add_subdirectory(vendor/faiss)

# 你自己的库
add_library(vlsm STATIC
    src/buffer.cpp
    src/level.cpp
    src/index_vlsm.cpp
    src/merge_policy/hierarchical_merge_policy.cpp
)
target_include_directories(vlsm
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/vendor/faiss>
)
target_link_libraries(vlsm faiss)   # 链接 faiss

# 可执行示例
add_executable(ingest_demo examples/ingest_demo.cpp)
target_link_libraries(ingest_demo vlsm)