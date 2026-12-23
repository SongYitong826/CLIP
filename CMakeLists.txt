cmake_minimum_required(VERSION 3.24)
project(vlsm_project LANGUAGES CXX)

# ========= 1. Optimization Level =========
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -g")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Ofast -march=native -mtune=native -DNDEBUG")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(Eigen3 REQUIRED NO_MODULE)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/vendor/faiss/CMakeLists.txt")
   message(FATAL_ERROR "Missing Faiss. Run git submodule update --init --recursive")
endif()
option(BUILD_TESTING "Build Faiss tests" OFF)

# ========= 2. Faiss Options =========
set(FAISS_ENABLE_AVX2    ON  CACHE BOOL "" FORCE)
set(FAISS_ENABLE_AVX512  ON  CACHE BOOL "" FORCE)
set(FAISS_ENABLE_FMA     ON  CACHE BOOL "" FORCE)
set(FAISS_ENABLE_GPU      OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_PYTHON   OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_OPENMP   ON  CACHE BOOL "" FORCE)
set(FAISS_ENABLE_BLAS     ON CACHE BOOL "" FORCE)
set(FAISS_OPT_LEVEL "avx512" CACHE STRING "" FORCE)

add_subdirectory(vendor/faiss EXCLUDE_FROM_ALL)

# ========= 3. AVX-512 Object Library =========
add_library(vlsm_avx512 OBJECT src/index_ivf_clip.cpp)
target_include_directories(vlsm_avx512 PUBLIC src)
target_link_libraries(vlsm_avx512 PUBLIC faiss OpenMP::OpenMP_CXX Eigen3::Eigen)
target_compile_options(vlsm_avx512 PRIVATE ${OpenMP_CXX_FLAGS})

# ========= 4. Other Common Sources =========
file(GLOB_RECURSE VLSM_OTHER_SRCS CONFIGURE_DEPENDS src/*.cpp)
list(REMOVE_ITEM VLSM_OTHER_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/src/index_ivf_clip.cpp)

# Keep the dispatch translation unit at the x86-64 baseline. Its AVX2 and
# AVX-512 kernels opt in with per-function target attributes, so -march=native
# cannot accidentally leak AVX-512 instructions into the AVX2/scalar paths.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set_source_files_properties(src/index_ivf_clip_disk.cpp PROPERTIES
        COMPILE_OPTIONS "-march=x86-64")
endif()

add_library(vlsm STATIC ${VLSM_OTHER_SRCS} $<TARGET_OBJECTS:vlsm_avx512>)
target_include_directories(vlsm PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)

target_link_libraries(vlsm PUBLIC faiss OpenMP::OpenMP_CXX Eigen3::Eigen)


# ========= 5. Executables =========
add_executable(test_ivf_clip examples/test_ivf_clip.cpp)
target_link_libraries(test_ivf_clip PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_ivf_clip_nprobe examples/test_ivf_clip_nprobe.cpp)
target_link_libraries(test_ivf_clip_nprobe PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_ivf_clip_disk examples/test_ivf_clip_disk.cpp)
target_link_libraries(test_ivf_clip_disk PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_optlayout examples/test_optlayout.cpp)
target_link_libraries(test_optlayout PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_ivf_clip_optlayout examples/test_ivf_clip_optlayout.cpp)
target_link_libraries(test_ivf_clip_optlayout PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_hivf_clip_optlayout examples/test_hivf_clip_optlayout.cpp)
target_link_libraries(test_hivf_clip_optlayout PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_ivf_clip2 examples/test_ivf_clip2.cpp)
target_link_libraries(test_ivf_clip2 PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_ivfflat examples/test_ivfflat.cpp)
target_link_libraries(test_ivfflat PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(bench_ivf_scan examples/bench_ivf_scan.cpp)
target_link_libraries(bench_ivf_scan PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(bench_nlist_sensitivity examples/bench_nlist_sensitivity.cpp)
target_link_libraries(bench_nlist_sensitivity PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(bench_lambda_shift examples/bench_lambda_shift.cpp)
target_link_libraries(bench_lambda_shift PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(bench_lambda_recall_target examples/bench_lambda_recall_target.cpp)
target_link_libraries(bench_lambda_recall_target PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(bench_lambda_fixed_probe examples/bench_lambda_recall_target.cpp)
target_link_libraries(bench_lambda_fixed_probe PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_ivfflat2 examples/test_ivfflat2.cpp)
target_link_libraries(test_ivfflat2 PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_hivf_clip examples/test_hivf_clip.cpp)
target_link_libraries(test_hivf_clip PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_hivf_clip_height examples/test_hivf_clip_height.cpp)
target_link_libraries(test_hivf_clip_height PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_vlsm examples/test_vlsm.cpp)
target_link_libraries(test_vlsm PRIVATE vlsm OpenMP::OpenMP_CXX)

add_executable(test_vlsm2 examples/test_vlsm2.cpp)
target_link_libraries(test_vlsm2 PRIVATE vlsm OpenMP::OpenMP_CXX)
