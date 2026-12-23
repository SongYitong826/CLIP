<h1 align="center">CLIP</h1>

<p align="center">
  <strong>Lightweight Cosine-Law-Based Inverted-List Pruning for IVF-Based Vector Search</strong><br>
  Yitong Song · Shuhang Lu · Pengcheng Zhang · Jianliang Xu
</p>

<p align="center">
  <strong>PVLDB 2027</strong> &nbsp;·&nbsp;
  <a href="Technical%20Report.pdf">Technical report</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="examples/">C++ examples</a>
</p>

CLIP uses the cosine law to **skip entire clusters** with a constant-time check. In each remaining inverted list, two binary searches narrow the scan to **one contiguous range**.

## Quick start

Linux x86-64 · C++17 · CMake ≥ 3.24 · [Faiss](vendor/faiss) · OpenMP · Eigen3 · BLAS/LAPACK

<details>
<summary>Install dependencies on Ubuntu or Debian</summary>

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake libgomp1 libeigen3-dev libopenblas-dev liblapack-dev
cmake --version
```

Tested with GCC 12 on an AVX-512 CPU. Build on the target host because Release uses `-march=native`. To select OpenBLAS explicitly, add `-DFAISS_ENABLE_MKL=OFF -DBLA_VENDOR=OpenBLAS` when configuring a fresh build.

</details>

```bash
git clone --recurse-submodules https://github.com/SongYitong826/CLIP.git
cd CLIP
cmake -S . -B release -DCMAKE_BUILD_TYPE=Release
cmake --build release --parallel 4
mkdir -p results
```

<details>
<summary><strong>Generate the toy dataset before running</strong> · Python 3 + NumPy</summary>

Run once from the repository root with NumPy 1.19 or newer. The generator creates 8,500 vectors, 16 queries and their exact L2 neighbors.

```bash
python3 - <<'PY'
from pathlib import Path
import numpy as np

path = Path("data/toy")
path.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(82)
base = rng.standard_normal((8500, 16), dtype=np.float32)
query = rng.standard_normal((16, 16), dtype=np.float32)
distances = ((query[:, None, :] - base[None, :, :]) ** 2).sum(axis=2)
neighbors = np.argsort(distances, axis=1)[:, :10].astype(np.int32)

def write_rows(name, rows):
    with (path / ("toy_" + name)).open("wb") as stream:
        for row in rows:
            stream.write(len(row).to_bytes(4, "little"))
            stream.write(row.tobytes())

write_rows("base.fvecs", base)
write_rows("query.fvecs", query)
write_rows("groundtruth.ivecs", neighbors)
PY
```

</details>

```bash
export OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
./release/test_ivf_clip data/toy 200 20 0.999
./release/test_ivfflat data/toy 200
```

Compare **recall@10** and **queries per second** in `results/`. Repeat the IVF-CLIP command to reuse the cached index.

## Usage guide

<details>
<summary>Use your own vectors</summary>

Match the file prefix to the directory name. For [SIFT](ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz), use the following layout.

```text
data/sift/
├── sift_base.fvecs
├── sift_query.fvecs
└── sift_groundtruth.ivecs
```

Each row starts with a little-endian int32 count. Store vectors as float32 and neighbor IDs as zero-based int32. Match base and query dimensions. Supply one row per query with at least ten neighbors ordered by increasing L2 distance.

</details>

<details>
<summary>Run IVF-CLIP, hierarchical IVF-CLIP, disk search and LSM-IVF</summary>

```bash
# IVF-CLIP and IVF-Flat
./release/test_ivf_clip data/sift 4096 20 0.999
./release/test_ivfflat data/sift 4096
./release/test_ivf_clip_optlayout data/sift 4096 20 0.999
./release/test_ivf_clip_nprobe data/sift 4096 20 0.999 100

# Hierarchical IVF-CLIP
./release/test_hivf_clip data/sift 4096 2 0.999 0.999
./release/test_hivf_clip_optlayout data/sift 4096 2 0.999 0.999

# Disk search and LSM-IVF
./release/test_ivf_clip_disk data/bytes 4096 20 0.999 1 auto
./release/test_vlsm data/sift 4096 0.999 0.999
```

- **IVF-CLIP** takes the dataset directory, list count, distance bins and pruning quantile. The quantile controls threshold estimation. Recall is measured separately.
- **HIVF-CLIP** takes the directory, list count, hierarchy height and two quantiles. Run each standard builder before its optimized counterpart.
- **Disk search** reads `bytes_base.bvecs`, `bytes_query.bvecs` and `bytes_groundtruth.ivecs` from `data/bytes/`.
- **LSM-IVF** uses `test_vlsm` for index construction. For incremental updates, `test_vlsm2` takes the same arguments and reads `<name>_base_1050k.fvecs`, `<name>_query.fvecs` and `<name>_groundtruth_<size>k.ivecs` for sizes 800 through 1050 in steps of 25.

</details>

<details>
<summary>Thread limits, probe counts and cached indexes</summary>

- Allow up to 64 OpenMP threads. Dynamic teams or a low `OMP_THREAD_LIMIT` can leave vectors unindexed. Set `OMP_DYNAMIC=FALSE` and check that the reloaded toy index reports `ntotal=8500`.
- IVF-CLIP evaluates up to 500 queries. Keep [probe counts](examples/clip_benchmark_config.h) within the number of lists.
- Use a fresh dataset directory when changing vectors or hierarchy settings, including upgrades from four to 20 leaf bins. IVF caches live in `<data_dir>/index/`. Repeated runs append to CSV files.

</details>
