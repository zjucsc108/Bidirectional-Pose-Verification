# Reproducing the registration experiments

The scripts evaluate the frozen parameters in [default.json](../configs/default.json). They generate the views and score the returned transforms directly. No training, calibration files, saved predictions, or GPU are needed. See the [build instructions](../README.md#quick-start) and [dataset guide](DATASET.md) first.

## Commands

Run from the repository root with the virtual environment active. Start with a subset to check the installation.

```bash
python -m pip install -r requirements-benchmark.txt
python experiments/dataset.py --data-root ./data
bash experiments/reproduce.sh --data-root ./data --limit 12 --output-dir outputs/smoke
```

To generate all four summaries, run the following command once. The default uses one process. A larger `--jobs` value speeds up Table II. The two latency protocols always use one process and one CPU thread.

```bash
bash experiments/reproduce.sh --data-root ./data --jobs 4 --output-dir outputs/full
```

For accuracy and ablations only, use `--accuracy-only`. This permits multiple worker processes for the main evaluation as well.

```bash
bash experiments/reproduce.sh --data-root ./data --accuracy-only --jobs 4 --output-dir outputs/accuracy
```

Each experiment also has a standalone entry point. Choose a fresh output directory when changing the test size or protocol. A run replaces the files it writes and leaves any other files in that directory untouched.

| Command after `python` | Output | Paper |
| --- | --- | --- |
| `experiments/evaluate.py --data-root ./data` | `accuracy.csv` and `latency.csv` | Tables I and III, proposed method |
| `experiments/ablation.py --data-root ./data` | `ablation.csv` | Table II and iteration counts in Section V-D |
| `experiments/timing.py --data-root ./data` | `early_stop.csv` | Paired timing in Section V-D |

The default output directory is `outputs/`. A smaller `--limit N` selects the first N trials per retention in seed-major order and marks the CSV rows as `subset`. These runs check the pipeline. Use all 3,798 trials per retention for paper comparisons.

## Input generation

[benchmark.json](../configs/benchmark.json) specifies the files, hashes, classes, random seeds and perturbation ranges. For each of the 1,266 objects in test classes 20–39, the three seeds are 122011, 132011 and 142011. The RNG seed is the trial seed plus 1,000,000 plus the object's zero-based index in the filtered test split.

1. Permute the original 2,048 points and divide them into two disjoint sets of 1,024.
2. For each side, draw a separate direction and retain points with the largest projections. Retentions of 40, 50, 60, 70 and 80 percent yield 410, 512, 614, 717 and 819 points per view. Retention describes the input size. Geometric overlap depends on the object and both directions.
3. Add Gaussian noise with standard deviation 0.01, clipped to ±0.05 for each coordinate. Perturb the source by a rotation with angle uniform in [0°, 20°] and a translation with length uniform in [0, 0.08]. The direction vectors come from normalized Gaussian draws.
4. Start from identity. Use the inverse perturbation as ground truth only for scoring. The five retentions share the partition, crop directions, noise and motion for a given object and seed.

The benchmark uses NumPy float64 coordinates. The reference environment used NumPy 2.1.3, SciPy 1.15.3, h5py 3.12.1, Eigen 3.4.0 and GCC 9.4. Numerical differences across toolchains can affect individual convergence decisions.

## Accuracy and ablation

**Table I.** `accuracy.csv` contains one row per retention plus a pooled row. RRE is the rotation angle of the relative rotation in degrees. RTE is the Euclidean translation error in normalized model units. Point RMSE compares the same source points under the prediction and ground truth. Average per-registration errors over finite poses, including poses outside the success thresholds.

SR is the percentage of all registrations meeting both strict upper bounds, with invalid poses counted as failures. The main bounds are 5° and 0.05, with boundary tolerances of `1e-9` degrees and `1e-12` units. The additional strict and loose bounds are (2°, 0.02) and (10°, 0.10). Kept and Repaired are success percentages among the initially successful and initially unsuccessful poses, respectively. Empty subgroups have undefined rates.

The reference pooled row has 12,291 successes in 18,990 trials. It preserves 2,267 of 2,810 initial successes and repairs 10,024 of 16,180 initial failures. The mean RRE, RTE and point RMSE are 4.68°, 0.0383 and 0.0565.

**Table II.** [ablation.json](../configs/ablation.json) defines the display order. Each row uses identical inputs at 40% and 70% retention and kernel scale multipliers of (1, 1). Variants reuse directional fits when possible. A fallback below its support threshold returns the initial pose.

| ID | Candidate and decision rule | SR at 40% | SR at 70% |
| --- | --- | ---: | ---: |
| `core` | Forward fit | 27.51% | 67.38% |
| `space` | Gated forward fit | 37.89% | 72.70% |
| `bidir` | Midpoint of two ungated fits | 30.65% | 71.80% |
| `joint` | Midpoint of two gated fits | 41.05% | 76.43% |
| `hard30` | Gated midpoint with fallback below 0.30 | 41.92% | 76.43% |
| `hard50` | Gated midpoint with fallback below 0.50 | 38.23% | 76.43% |
| `v1` | Damped gated midpoint | 43.87% | 76.43% |
| `fast` | Damped gated midpoint with displacement stopping | 43.73% | 77.25% |

`ablation.csv` reports mean RRE and RTE as well as SR. For `v1` and `fast` it also reports the mean sum of the forward and reverse iteration counts across all 3,798 registrations per retention. At 40% these means were 51.81 and 33.78. At 70% they were 37.87 and 20.54.

## Timing

**Table III.** Warm up four registrations for each input size. Then time all 3,798 registrations at that size, starting again from the first input. The timer covers point preprocessing, both fits and verification. It excludes loading, compilation, pair generation, warm-up, scoring and output. Pool all 18,990 individual durations before computing mean, median and P90 in milliseconds.

**Stopping control.** For each of the 40% and 70% conditions, the first four inputs from the first seed are warm-ups. Use the next 100 inputs for paired timings, with the order randomized using seed 26490. Both runs reuse the neighborhoods for normal estimation and point spacing. Only the displacement tolerance changes, from zero to 0.025. The original solver's stopping criterion stays active in both runs.

The paired control reports medians over those 100 inputs. The full-set iteration means above use a different denominator. Do not compare absolute times across different machines or use parallel accuracy runs to estimate latency. The [baseline guide](BASELINES.md) records the settings for running the eight comparison configurations separately.
