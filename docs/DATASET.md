# ModelNet40 test data

The synthetic demo runs without a dataset. To reproduce the paper's experiments, use the **PointNet HDF5 edition of ModelNet40 with 2,048 points per object**. The loader expects the original point order and class labels. Raw CAD meshes and resampled point clouds produce different inputs.

## Download and extract

Download [modelnet40_ply_hdf5_2048.zip from Hugging Face](https://huggingface.co/datasets/Msun/modelnet40/resolve/main/modelnet40_ply_hdf5_2048.zip) (435 MB). The [original Stanford archive](https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip) is the source used by [PointNet](https://github.com/charlesq34/pointnet/blob/master/provider.py). The [mirror's file page](https://huggingface.co/datasets/Msun/modelnet40/blob/main/modelnet40_ply_hdf5_2048.zip) lists this SHA-256 digest for the ZIP.

```text
f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7
```

Extract only the two test files. The following command assumes you are in the repository root and the archive is in your Downloads folder.

```bash
unzip "$HOME/Downloads/modelnet40_ply_hdf5_2048.zip" \
  'modelnet40_ply_hdf5_2048/ply_data_test[01].h5' -d ./data
```

The resulting directory should contain these files.

```text
data/
└── modelnet40_ply_hdf5_2048/
    ├── ply_data_test0.h5
    └── ply_data_test1.h5
```

## Verify and run

After building the solver and installing the benchmark dependencies, verify the input files before starting the full benchmark.

```bash
python experiments/dataset.py --data-root ./data
bash experiments/reproduce.sh --data-root ./data
```

For an existing installation, pass the directory containing `modelnet40_ply_hdf5_2048` or the directory holding the two HDF5 files directly. The verification step checks the file digests and data layout.

| File | SHA-256 of the extracted file |
| --- | --- |
| `ply_data_test0.h5` | `fb1631826ff4102aac03ee8a59ed309f8ce839a210b6da1a40a2e4d45bba9d56` |
| `ply_data_test1.h5` | `dc002c8e9e168cedd22afbdfa8f1fae19d0f2fafb6efa993e4c88fbcaee8f353` |

The benchmark reads XYZ coordinates from `data` and zero-based class IDs from `label`. It takes classes 20–39 in file and row order, yielding 1,047 objects from the first file and 219 from the second. Three random trials per object give 3,798 registrations at each of five retention levels. The [evaluation protocol](REPRODUCIBILITY.md) describes the measurements.

The repository contains no ModelNet40 samples. Please consult the [ModelNet project](https://modelnet.cs.princeton.edu/) for dataset terms and attribution.
