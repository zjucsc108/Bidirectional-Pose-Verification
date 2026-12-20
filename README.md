# Bidirectional Pose Verification for Local Registration of Partially Overlapping Point Clouds

**[Quick start](#quick-start) · [Python API](#python-api) · [Dataset](docs/DATASET.md) · [Reproduction](docs/REPRODUCIBILITY.md) · [Baselines](docs/BASELINES.md)**

This repository implements a CPU solver for refining a rough alignment between two 3D point clouds. It takes XYZ coordinates and an optional initial pose. It needs no training, pretrained weights, or known correspondences.

Partial overlap makes a small point-to-plane residual ambiguous. A point can be close to the tangent plane of a distant surface. The solver uses three checks to decide how far to move the source.

1. **Spatial gate.** Reject correspondences whose Euclidean distance exceeds a threshold based on point spacing.
2. **Bidirectional verification.** Fit both directions independently, invert the reverse estimate, and compute their midpoint. When few points support that pose, shrink the correction more strongly as the two fits disagree.
3. **Displacement stopping.** Use a precomputed second moment to measure the point motion of each step in constant time and stop the current scale when motion is small.

## Quick start

Use Linux, Python 3.10–3.13, a C++14 compiler with OpenMP, and Eigen 3.4. The reference build used Python 3.13.5 and GCC 9.4. On Debian or Ubuntu, install `g++`, `libeigen3-dev` and `python3-venv`. Run the following commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash build.sh
python examples/demo.py
python -m unittest discover -s tests -v
```

The build uses the bundled FR-ICP headers and your local Eigen installation. For a custom Eigen path, set `EIGEN3_INCLUDE_DIR` to the directory containing both `Eigen/` and `unsupported/` before running `bash build.sh`. The build itself does not access the network.

The demo generates two cropped, noisy views of an asymmetric surface and compares the initial and refined poses with the known transform. On the reference system, the rotation error fell from 7.89° to 0.06° and the translation error from 0.03489 to 0.00022. To save a visual comparison, run `python -m pip install "matplotlib>=3.7"` and run `python examples/demo.py --plot outputs/demo.png`.

## Python API

```python
import numpy as np
from bpv import refine

source = np.load("source.npy", allow_pickle=False)   # N x 3
target = np.load("target.npy", allow_pickle=False)   # M x 3
T, info = refine(source, target, T0=np.eye(4))
aligned = source @ T[:3, :3].T + T[:3, 3]
print(info["iterations"], info["alpha"])
```

- Supply at least 16 finite XYZ points per cloud, in the same units, with nonzero point spacing. The point counts may differ. The solver estimates normals internally.
- `T0` is an optional 4 × 4 rigid transform from source to target. The default is identity. The returned `T` already includes `T0` and applies directly to the original source.
- `iterations` counts updates across both fits. `alpha` is the fraction of the proposed correction retained after verification. Set `tol=0.0` to disable the displacement stopping test.
- This is a local solver. For large motions, supply an initial estimate from a coarse alignment step. The main evaluation used initial rotations of at most 20°.

The command-line example accepts NumPy arrays or whitespace-delimited XYZ rows. Use `--initial` for an optional 4 × 4 matrix.

```bash
python examples/register.py source.xyz target.xyz --initial initial.txt --output outputs/pose.txt
```

## Reproduce the paper

Download the [ModelNet40 HDF5 archive](https://huggingface.co/datasets/Msun/modelnet40/resolve/main/modelnet40_ply_hdf5_2048.zip) separately. Follow the [dataset guide](docs/DATASET.md) to extract just the two test files. The repository includes no dataset samples or precomputed predictions.

```bash
python -m pip install -r requirements-benchmark.txt
python experiments/dataset.py --data-root ./data
bash experiments/reproduce.sh --data-root ./data --output-dir ./outputs
```

The scripts reproduce the proposed method in Tables I and III, all eight variants in Table II, and the separate stopping experiment. For a short check, run `bash experiments/reproduce.sh --data-root ./data --limit 12 --output-dir ./outputs/smoke`. The [reproduction guide](docs/REPRODUCIBILITY.md) covers single-thread timing and parallel accuracy runs. For the eight external comparisons, see [upstream code and settings](docs/BASELINES.md).

### Reference results

Registration succeeds when rotation error is below 5° and translation error is below 0.05 in normalized model units. Each retention level uses 3,798 trials across the same 1,266 held-out objects.

| Retention | 40% | 50% | 60% | 70% | 80% | Pooled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Success rate | 43.73% | 53.82% | 65.69% | 77.25% | 83.12% | **64.72%** |
| Successful registrations | 1,661 | 2,044 | 2,495 | 2,934 | 3,157 | **12,291** |

On one Intel Xeon Gold 6230 thread, the paper reports a mean of **23.04 ms**, a median of **23.31 ms**, and a 90th percentile of **29.25 ms** per registration over 18,990 trials. Timing depends on the compiler, hardware, and system load.

## License

The original implementation is released under the [MIT License](LICENSE). The six upstream headers retain their respective licenses and attribution. See [third-party notices](THIRD_PARTY_NOTICES.md).
