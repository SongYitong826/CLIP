# CLIP

**Lightweight Cosine-Law-Based Inverted-List Pruning for IVF-Based Vector Search**

CLIP uses the cosine law to skip candidates during inverted-list scans for approximate nearest-neighbor search. This repository includes IVF-CLIP, hierarchical IVF-CLIP (HIVF-CLIP), an LSM-based index (VLSM), and optimized in-memory and disk-backed implementations. See the [technical report](Technical%20Report.pdf) for the method.

## Build on Linux

Use an x86-64 Linux machine with a C++17 compiler, CMake 3.24 or newer, OpenMP, Eigen3, BLAS and LAPACK. The reference build uses GCC 12 on an AVX-512 CPU. Release builds use `-march=native`, so build on the machine that will run the binaries. The CPU build uses the pinned [Faiss submodule](vendor/faiss) and does not require CUDA or Python bindings.

On Debian or Ubuntu, install the build tools and OpenBLAS development packages. Check the CMake version because some distributions ship older releases.

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake libgomp1 libeigen3-dev libopenblas-dev liblapack-dev
cmake --version
```

Clone the repository and run the remaining commands from its root. For an existing checkout, start at the submodule update.

```bash
git clone https://github.com/SongYitong826/CLIP.git
cd CLIP
git submodule update --init --recursive
cmake -S . -B release -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build release --parallel 4
mkdir -p results
```

To select OpenBLAS on a machine with multiple BLAS installations, configure a fresh build directory with `-DFAISS_ENABLE_MKL=OFF -DBLA_VENDOR=OpenBLAS`.

## Quick start with synthetic data

This optional example uses Python 3 and NumPy 1.20 or newer (`sudo apt-get install python3-numpy`). It generates a small dataset and computes its exact L2 neighbors. Use a fresh `data/toy` directory so that an old index cannot be reused accidentally.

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

export OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
./release/test_ivf_clip data/toy 200 20 0.999
```

The first run trains an index, estimates pruning thresholds and searches the queries. Repeat the last command to load the saved index. Check that the loaded index contains all 8,500 vectors. Some builders request up to 64 OpenMP threads and partition work manually. A lower `OMP_THREAD_LIMIT` can leave vectors unindexed.

## Use your own dataset

The final directory name determines the filename prefix. For example, place the files from the [SIFT archive](ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz) under `data/sift/` as follows.

```text
data/sift/
├── sift_base.fvecs
├── sift_query.fvecs
└── sift_groundtruth.ivecs
```

Each row starts with a little-endian 32-bit count followed by that many values. Use float32 vectors in `.fvecs` and zero-based int32 neighbor IDs in `.ivecs`. Base and query vectors must have the same dimension. Supply one ground-truth row per query, ordered by increasing L2 distance, with at least ten neighbors for recall@10.

## Run the search programs

```bash
./release/test_ivf_clip data/sift 4096 20 0.999
./release/test_ivfflat data/sift 4096
./release/test_ivf_clip_optlayout data/sift 4096 20 0.999
./release/test_hivf_clip data/sift 4096 2 0.999 0.999
./release/test_hivf_clip_optlayout data/sift 4096 2 0.999 0.999
```

For `test_ivf_clip`, the arguments after the dataset directory are the number of inverted lists (`nlist`), the number of distance bins (`N`) and the quantile used to estimate the pruning thresholds. The quantile does not specify a target recall. The program evaluates up to 500 queries over the probe counts defined in [clip_benchmark_config.h](examples/clip_benchmark_config.h). Choose an `nlist` large enough for the probe range.

| Program | Inputs and behavior |
| --- | --- |
| `test_ivfflat` | Run the IVF-Flat baseline with the same dataset and list count. |
| `test_ivf_clip_optlayout` | Run `test_ivf_clip` first with identical arguments to create the required index. |
| `test_ivf_clip_nprobe` | Supply the same four arguments and a fifth argument for the probe count. |
| `test_hivf_clip` | Pass the dataset directory, list count, hierarchy height and the two quantiles. |
| `test_hivf_clip_optlayout` | Build the matching hierarchical index with `test_hivf_clip` first. |
| `test_ivf_clip_disk` | Use byte vectors in `<name>_base.bvecs` and `<name>_query.bvecs` with the same ground-truth format. Example command is `./release/test_ivf_clip_disk data/bytes 4096 20 0.999 1 auto`. |
| `test_vlsm` | Build or load an LSM-based index with `<data_dir> <nlist> <quantile1> <quantile2>`. |
| `test_vlsm2` | Use the same arguments with `<name>_base_1050k.fvecs`, `<name>_query.fvecs` and checkpoint files named `<name>_groundtruth_800k.ivecs` through `<name>_groundtruth_1050k.ivecs` in steps of 25k. |

## Local files and cache reuse

The programs need write access to the dataset directory for index files and to `results/` for measurements. The IVF examples cache indexes under `<data_dir>/index/` and append measurements to CSV files. Use a fresh dataset directory when replacing vectors or changing hierarchy settings. Cache filenames do not encode every parameter. If you have an older HIVF cache built with four leaf bins, rebuild it in a fresh directory with the current 20-bin configuration.

The [C++ examples](examples/) are the entry points for the benchmarks. Datasets, cached indexes, run logs, measurements and plotting scripts are excluded from this distribution.
