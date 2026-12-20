# Third-party notices

The [project license](LICENSE) covers the project's original code. The third-party files below retain their own copyright and license notices.

## Included source files

The solver builds on *Fast and Robust Iterative Closest Point* by Juyong Zhang, Yuxin Yao and Bailin Deng. The six headers under [third_party/fricp](third_party/fricp/) come from [Fast-Robust-ICP at commit `d6fdc92`](https://github.com/yaoyx689/Fast-Robust-ICP/tree/d6fdc925606749e4f4fa0290e92df2b6cb9e3f6a). The build derives the registration variants from these unmodified headers.

| File under `third_party/fricp/` | Attribution and terms |
| --- | --- |
| `FRICP.h`, `AndersonAcceleration.h`, `Types.h` | Fast-Robust-ICP, copyright © 2020 yaoyuxin. See the [upstream MIT license](third_party/fricp/LICENSE). |
| [ICP.h](third_party/fricp/ICP.h) | Included by Fast-Robust-ICP. The header credits *Sparse Iterative Closest Point* by Sofien Bouaziz, Andrea Tagliasacchi and Mark Pauly, copyright © 2013 LGG, EPFL. |
| [median.h](third_party/fricp/median.h) | libigl, copyright © 2013 Alec Jacobson. See the [Mozilla Public License 2.0](third_party/fricp/MPL-2.0). |
| [include/nanoflann.hpp](third_party/fricp/include/nanoflann.hpp) | Copyright © 2008–2009 Marius Muja and David G. Lowe, © 2011 Jose Luis Blanco. The header includes the BSD 2-Clause license and disclaimer. |

## External dependencies and resources

The C++ build uses a system compiler with OpenMP and [Eigen](https://eigen.tuxfamily.org/). The Python solver uses [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/). The benchmark also uses [h5py](https://www.h5py.org/). These dependencies are installed separately.

The [baseline settings](docs/BASELINES.md) link to the upstream implementations of small_gicp (MIT), GenZ-ICP (MIT), G-CVO (CC BY-NC-ND 4.0) and MMD-Reg (BSD 3-Clause). No code from those four projects is included.

[ModelNet40](https://modelnet.cs.princeton.edu/) and the [PointNet](https://github.com/charlesq34/pointnet) HDF5 files are distributed separately. See the [dataset guide](docs/DATASET.md) for download links and file checksums.
