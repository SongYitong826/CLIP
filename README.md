# LSMForVectorDB

A hierarchical, LSM-style vector index that combines
- in-memory SQ buffer  
- on-demand IVF-SQ segments  
- hierarchical clustering via `HierarchicalMergePolicy`  

## Quick Start

### 1. Prerequisites
- GCC ≥ 9  or Clang ≥ 12  
- CMake ≥ 3.15  
- OpenBLAS & LAPACK  
  Ubuntu / Debian  
  ```bash
  sudo apt install libopenblas-dev liblapack-dev

### 2. Clone & Build
git clone --recursive https://github.com/<your-user>/LSMForVectorDB.git
cd LSMForVectorDB

### 3.Configure & compile
mkdir build && cd build
cmake ..            # -DFAISS_ENABLE_GPU=ON if you need GPU
cmake --build . -j  # parallel build

### 4.Run the demo
./ingest_demo
