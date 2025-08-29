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
  ```

### 2. Clone & Build
<pre>
```bash
git clone git@github.com:SongYitong826/LSMForVectorDB.git
cd LSMForVectorDB
```
</pre>


### 3.Configure & compile
<pre>
```bash
mkdir build && cd build
cmake ..            # -DFAISS_ENABLE_GPU=ON if you need GPU
cmake --build . -j  # parallel build
```
</pre>

### 4.Run the demo
<pre>
```bash
./ingest_demo
  ```
</pre>

