cmake_minimum_required(VERSION 3.15)
project(vlsm_project LANGUAGES CXX)

# ========= 1. 优化等级 =========
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -g ${OpenMP_CXX_FLAGS}")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Ofast -march=native -mtune=native -DNDEBUG ${OpenMP_CXX_FLAGS}")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ===== 手动指定 MKL 路径 =====
set(MKLROOT "/opt/intel/oneapi/mkl/2025.2")
include_directories(${MKLROOT}/include)
link_directories(${MKLROOT}/lib)

# ===== OpenMP =====
find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    message(STATUS "Found OpenMP: ${OpenMP_CXX_FLAGS}")
endif()


# ========= 2. Faiss 选项 =========
set(FAISS_ENABLE_AVX2    ON  CACHE BOOL "" FORCE)
set(FAISS_ENABLE_AVX512  ON  CACHE BOOL "" FORCE)
set(FAISS_ENABLE_FMA     ON  CACHE BOOL "" FORCE)
set(FAISS_ENABLE_GPU      OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_PYTHON   OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_OPENMP   ON  CACHE BOOL "" FORCE)
set(FAISS_OPT_LEVEL "avx512" CACHE STRING "" FORCE)

add_subdirectory(vendor/faiss)

# ========= 3. 你的 AVX-512 对象库 =========
add_library(vlsm_avx512 OBJECT src/index_ivfflat_sorted.cpp)
# target_compile_options(vlsm_avx512 PRIVATE
#    ${FAISS_CXXFLAGS_EXTRA}
#    -mavx512f -mfma -mavx512dq
#)
target_include_directories(vlsm_avx512 PUBLIC src)
target_link_libraries(vlsm_avx512 PUBLIC faiss)

# ========= 4. 其余普通源 =========
file(GLOB_RECURSE VLSM_OTHER_SRCS CONFIGURE_DEPENDS src/*.cpp)
list(REMOVE_ITEM VLSM_OTHER_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/src/index_ivfflat_sorted.cpp)

add_library(vlsm STATIC ${VLSM_OTHER_SRCS} $<TARGET_OBJECTS:vlsm_avx512>)
target_include_directories(vlsm PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
target_link_libraries(vlsm PUBLIC
    faiss
    OpenMP::OpenMP_CXX
    mkl_intel_lp64
    mkl_core
    mkl_sequential
    pthread
    m
    dl
)

# ========= 5. 可执行文件 =========
add_executable(test_ivfflat_sorted examples/test_ivfflat_sorted.cpp)
target_link_libraries(test_ivfflat_sorted PRIVATE
    vlsm
    OpenMP::OpenMP_CXX
    mkl_intel_lp64
    mkl_core
    mkl_intel_thread
    pthread
    m
    dl
)

add_executable(test_ivfflat examples/test_ivfflat.cpp)
target_link_libraries(test_ivfflat PRIVATE
    vlsm
    OpenMP::OpenMP_CXX
    mkl_intel_lp64
    mkl_core
    mkl_intel_thread
    pthread
    m
    dl
)