# Baselines in Tables I and III

The benchmark scripts run the proposed method and its ablations. This page records the eight comparison settings used in the paper for readers running the upstream solvers separately. The initial pose in Table I is the identity transform and requires no solver.

## Implementations and settings

Each source link pins the version used in the experiments. A star marks a tuned configuration.

| Table row | Device | Source | Parameters |
| --- | --- | --- | --- |
| FR-ICP | CPU | [Fast-Robust-ICP](https://github.com/yaoyx689/Fast-Robust-ICP/tree/d6fdc925606749e4f4fa0290e92df2b6cb9e3f6a) | Point-to-plane, scale multipliers `(3, 1/6)` |
| FR-ICP★ | CPU | [Fast-Robust-ICP](https://github.com/yaoyx689/Fast-Robust-ICP/tree/d6fdc925606749e4f4fa0290e92df2b6cb9e3f6a) | Point-to-plane, scale multipliers `(0.5, 1.5)` |
| GICP | CPU | [small_gicp 1.0.1](https://github.com/koide3/small_gicp/tree/v1.0.1) | Maximum correspondence distance 0.10 |
| VGICP | CPU | [small_gicp 1.0.1](https://github.com/koide3/small_gicp/tree/v1.0.1) | Maximum correspondence distance 0.06, voxel size 0.12 |
| GenZ-ICP | CPU | [GenZ-ICP](https://github.com/cocel-postech/genz-icp/tree/ba0e648f7f38d5fb266a6d48b2b0dd21dfe6778d) | Voxel size 0.075, 20 points per voxel, maximum correspondence distance 0.10 |
| G-CVO | GPU | [G-CVO](https://github.com/ToyotaResearchInstitute/gcvo/tree/d1268382faf8853499e6f72abe1096ff396a1ae0) | Geometry only, dense kernel, length scale from 0.15 to 0.05, at most 100 iterations |
| MMD-Reg | GPU | [MMD-Reg](https://github.com/csiro-robotics/mmd-reg/tree/51c5f5349ccb6d94ea5a875170bdb555d60f837f) | Initial length scale 1, four levels |
| MMD-Reg★ | GPU | [MMD-Reg](https://github.com/csiro-robotics/mmd-reg/tree/51c5f5349ccb6d94ea5a875170bdb555d60f837f) | Initial length scale 1/32, four levels |

## Adapter details

**FR-ICP.** Estimate both clouds' normals by PCA on 16 nearest neighbors. Divide both clouds by the larger of their two bounding-box diagonals, keep the common origin, and restore the output translation to input units. Use `point_to_plane_GN` with Welsch weights and Anderson acceleration. The two multipliers set `nu_begin_k` and `nu_end_k`. The forward-fit ablation in Table II uses a separate schedule of `(1, 1)`.

**GICP and VGICP.** Call `small_gicp.align(target, source, initial_pose, ...)` and take `T_target_source`. Use downsampling resolution 0.005, one thread, at most 100 iterations, and rotation and translation tolerances of `1e-5`.

**GenZ-ICP.** Build a fresh target map for each registration with `VoxelHashMap(0.075, 100.0, 400.0, 0.1, 20)`. Add all target points. Register the source with `Registration(150, 0.0001)`, a maximum correspondence distance of 0.10 and a kernel parameter of `0.10 / 9`. Run TBB with a single thread and discard the map after each trial.

**G-CVO.** Start from the upstream `gcvo_params/test.yaml` with `use_features=0` and `max_iterations=100`. Convert XYZ coordinates to `PointS1`, set the feature channel to zero, and call `compute_covariance(0.1, 100, 12, 8, false, true)` on each cloud. Pass the target first to `align`, take `T_s2t`, and synchronize CUDA before recording the elapsed time.

**MMD-Reg.** Use JAX 0.8.2 and JAXopt 0.8.5 with float32 inputs and the highest matrix multiplication precision. Starting with `jax.random.key(0)`, split the key at each level and draw 256 three-dimensional Laplace frequency vectors. Divide them by the current length scale and halve the scale for each successive level. Carry the pose between Levenberg–Marquardt solves with Cholesky factorization, initial damping 1, tolerance `1e-5` and at most 100 iterations per level. Use a JIT-compiled function on one registration at a time and transfer the result to the host before stopping the timer.

## Shared evaluation protocol

Use the same [test views](DATASET.md) for every method and keep the settings fixed across retention levels. Start from identity and score the source-to-target pose against the inverse of the sampled perturbation. A registration succeeds when the rotation error is below 5° and the translation error is below 0.05 in normalized model units. Invalid estimates count as failures.

The timing runs used one Intel Xeon Gold 6230 thread or one NVIDIA RTX 4090. Warm up each input size with four registrations, then time all 3,798 trials individually. Include preprocessing, alignment and GPU result transfer. Exclude file access, initialization, compilation, warm-up and scoring. Pool all 18,990 elapsed times per method before computing the mean, median and 90th percentile in milliseconds. Compare timings within each hardware group.
