# CLIP

## 1. Environment Requirements

- Compiler
  - GCC ≥ 9 or Clang ≥ 12
- Build System
  - CMake ≥ 3.24.0
- Dependencies
```bash
  sudo apt install libopenblas-dev liblapack-dev
```
---

## 2. Clone & Configure
```bash
git clone xxxxxx
cd CLIP
git submodule update --init --recursive
```
---

## 3. Build
```bash
mkdir build
cd build
cmake -B release -DCMAKE_BUILD_TYPE=Release ..
cmake --build release -j
```
---

## 4. Datasets

Create a dataset directory:
```bash
mkdir vector_data
```
dataset links (use `wget`, `curl`, or others to download)
``` bash
GloVe (glove1.2m)
  https://www.cse.cuhk.edu.hk/systems/hash/gqr/dataset/glove1.2m.tar.gz

SIFT (sift1m)
  ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz

Deep (deep1M)
  https://www.cse.cuhk.edu.hk/systems/hash/gqr/dataset/deep1M.tar.gz

Tiny (tiny5m)
  https://www.cse.cuhk.edu.hk/systems/hash/gqr/dataset/tiny5m.tar.gz

MSong (msong)
  https://www.cse.cuhk.edu.hk/systems/hash/gqr/dataset/msong.tar.gz

GIST (gist1m)
  ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz
```
Each dataset directory should contain:

- *base.fvecs
- *query.fvecs
- *groundtruth.ivecs

---

## 5. Running Experiments

### 5.1 IVF-Flat
```bash
./release/test_ivfflat <data_dir> <nlist> # CLIP implementation without pruning

./release/test_ivfflat2 <data_dir> <nlist> # faiss implementation
```
\<data_dir\>: directory containing base.fvecs, query.fvecs, and groundtruth.ivecs

\<nlist\>: number of clusters

---

### 5.2 IVF-Clip
```bash
./release/test_ivf_clip <data_dir> <nlist> <N> <quantile>
```
\<N\>: number of slices

\<quantile\>: quantile for choosing lambda

---

### 5.3 Hierarchical IVF-Clip (HIVF-Clip)
```bash
./release/test_hivf_clip <data_dir> <nlist> <height> <quantile1> <quantile2>
```

\<height\>: hierarchy height

\<quantile1\>: quantile for level 0

\<quantile2\>: quantile for level 1 / 2 / ...

---

### 5.4 VLSM
```bash
./release/test_vlsm <data_dir> <nlist> <quantile1> <quantile2>
```
\<quantile1\>: quantile for level 0 (IVF-CLIP structure)

\<quantile2\>: quantile for level 1 / 2 / ... (HIVF-CLIP structure)

---
