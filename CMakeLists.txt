cmake_minimum_required(VERSION 3.15)
project(vlsm_project LANGUAGES CXX)

# ========= 1. Optimization Level =========
 if (CMAKE_BUILD_TYPE STREQUAL "Debug")
     set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -g ${OpenMP_CXX_FLAGS}")
 else()
     set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Ofast -march=native -mtune=native -DNDEBUG ${OpenMP_CXX_FLAGS}")
 endif()

 set(CMAKE_CXX_STANDARD 17)
 set(CMAKE_CXX_STANDARD_REQUIRED ON)

## ===== Manually specify MKL path =====
# set(MKLROOT "/opt/intel/oneapi/mkl/2025.2")
# set(CMAKE_INSTALL_RPATH "${MKLROOT}/lib")
# set(CMAKE_BUILD_RPATH "${MKLROOT}/lib")
# include_directories(${MKLROOT}/include)
# link_directories(
#     ${MKLROOT}/lib
#     /opt/intel/oneapi/compiler/2025.2/lib
# )

# ===== OpenMP =====
 find_package(OpenMP REQUIRED)
 if(OpenMP_CXX_FOUND)
     message(STATUS "Found OpenMP: ${OpenMP_CXX_FLAGS}")
 endif()


# ========= 2. Faiss Options =========
 set(FAISS_ENABLE_AVX2    ON  CACHE BOOL "" FORCE)
 set(FAISS_ENABLE_AVX512  ON  CACHE BOOL "" FORCE)
 set(FAISS_ENABLE_FMA     ON  CACHE BOOL "" FORCE)
 set(FAISS_ENABLE_GPU      OFF CACHE BOOL "" FORCE)
 set(FAISS_ENABLE_PYTHON   OFF CACHE BOOL "" FORCE)
 set(FAISS_ENABLE_OPENMP   ON  CACHE BOOL "" FORCE)
 set(FAISS_ENABLE_BLAS     ON CACHE BOOL "" FORCE)
 set(FAISS_OPT_LEVEL "avx512" CACHE STRING "" FORCE)

 add_subdirectory(vendor/faiss)

 # ========= 3. Your AVX-512 Object Library =========
 add_library(vlsm_avx512 OBJECT src/index_ivf_clip.cpp)
 target_include_directories(vlsm_avx512 PUBLIC src)
 target_link_libraries(vlsm_avx512 PUBLIC faiss OpenMP::OpenMP_CXX)
 target_compile_options(vlsm_avx512 PRIVATE ${OpenMP_CXX_FLAGS})

 # ========= 4. Other Common Sources =========
 file(GLOB_RECURSE VLSM_OTHER_SRCS CONFIGURE_DEPENDS src/*.cpp)
 list(REMOVE_ITEM VLSM_OTHER_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/src/index_ivf_clip.cpp)

 add_library(vlsm STATIC ${VLSM_OTHER_SRCS} $<TARGET_OBJECTS:vlsm_avx512>)
 target_include_directories(vlsm PUBLIC
     $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
 )

 target_link_libraries(vlsm PUBLIC faiss OpenMP::OpenMP_CXX)


# ========= 5. Executables =========
 add_executable(test_ivf_clip examples/test_ivf_clip.cpp)
 target_link_libraries(test_ivf_clip PRIVATE vlsm OpenMP::OpenMP_CXX)

 add_executable(test_ivf_clip2 examples/test_ivf_clip2.cpp)
 target_link_libraries(test_ivf_clip2 PRIVATE vlsm OpenMP::OpenMP_CXX)

 add_executable(test_ivfflat examples/test_ivfflat.cpp)
 target_link_libraries(test_ivfflat PRIVATE vlsm OpenMP::OpenMP_CXX)

 add_executable(test_ivfflat2 examples/test_ivfflat2.cpp)
 target_link_libraries(test_ivfflat2 PRIVATE vlsm OpenMP::OpenMP_CXX)

 add_executable(test_hivf_clip examples/test_hivf_clip.cpp)
 target_link_libraries(test_hivf_clip PRIVATE vlsm OpenMP::OpenMP_CXX)

 add_executable(test_vlsm examples/test_vlsm.cpp)
 target_link_libraries(test_vlsm PRIVATE vlsm OpenMP::OpenMP_CXX)

 add_executable(test_vlsm2 examples/test_vlsm2.cpp)
 target_link_libraries(test_vlsm2 PRIVATE vlsm OpenMP::OpenMP_CXX)

 # add_executable(test_buffer examples/test_buffer.cpp)
 # target_link_libraries(test_buffer PRIVATE vlsm OpenMP::OpenMP_CXX)



# cmake_minimum_required(VERSION 3.15)
# project(vlsm_project LANGUAGES CXX)
# 
# set(CMAKE_CXX_STANDARD 17)
# set(CMAKE_CXX_STANDARD_REQUIRED ON)
# find_package(OpenMP REQUIRED)
# 
# # ======  Default disable GPU ======
# set(FAISS_ENABLE_GPU      OFF CACHE BOOL "" FORCE)
# set(FAISS_ENABLE_PYTHON   OFF CACHE BOOL "" FORCE)
# set(FAISS_ENABLE_OPENMP   ON  CACHE BOOL "" FORCE)
# 
# # ======  Add Faiss  ======
# add_subdirectory(vendor/faiss)
# 
# # ======  Your Library  ======
# file(GLOB_RECURSE VLSM_SRCS CONFIGURE_DEPENDS src/*.cpp)
# add_library(vlsm STATIC ${VLSM_SRCS})
# 
# target_include_directories(vlsm PUBLIC
#     $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
# )
# target_link_libraries(vlsm PUBLIC faiss OpenMP::OpenMP_CXX)
# 
# # ======  Original Tests ======
# add_executable(test_buffer examples/test_buffer.cpp)
# target_link_libraries(test_buffer PRIVATE vlsm)
# 
# add_executable(test_ivf_clip examples/test_ivf_clip.cpp)
# target_link_libraries(test_ivf_clip PRIVATE vlsm OpenMP::OpenMP_CXX)
# 
# add_executable(test_ivfflat examples/test_ivfflat.cpp)
# target_link_libraries(test_ivfflat PRIVATE vlsm OpenMP::OpenMP_CXX)