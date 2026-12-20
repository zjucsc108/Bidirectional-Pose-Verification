"""Shared entry points for the CPU experiments."""

import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path


def single_thread():
    # Must precede loading NumPy, SciPy or the native solver.
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"


def settings(description):
    from .dataset import TRIALS, load_test

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Directory containing modelnet40_ply_hdf5_2048 or the two HDF5 files",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="Destination for summary CSVs"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=TRIALS,
        help=f"Use the first N trials per retention for a quick check (max {TRIALS})",
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="Worker processes for ablations and accuracy-only runs"
    )
    parser.add_argument(
        "--accuracy-only", action="store_true", help="Skip timing and permit parallel evaluation"
    )
    args = parser.parse_args()
    if args.jobs < 1 or not 1 <= args.limit <= TRIALS:
        parser.error(f"--jobs must be positive and --limit must be in [1, {TRIALS}]")
    try:
        objects, _, _ = load_test(args.data_root)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.scope = "full" if args.limit == TRIALS else "subset"
    if args.scope == "subset":
        print(f"Subset run with up to {args.limit} trials per retention.", flush=True)
    return args, objects


def ablation_config():
    from .dataset import CONFIGS

    return json.loads((CONFIGS / "ablation.json").read_text(encoding="utf-8"))


def write_rows(args, name, rows):
    path = args.output_dir / name
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["scope", *rows[0]])
        writer.writeheader()
        for row in rows:
            writer.writerow({"scope": args.scope, **row})
    print(f"Wrote {path}", flush=True)


def _initialize(objects, score):
    # Share read-only input clouds once per process. Workers receive only indices.
    global _objects, _score
    _objects, _score = objects, score


def _worker(task):
    from .dataset import trial

    return _score(*trial(_objects, *task))


def run_trials(objects, retention, count, jobs, score):
    """Keep trial order deterministic regardless of worker count."""
    from .dataset import trial

    if jobs == 1:
        return [score(*trial(objects, i, retention)) for i in range(count)]
    tasks = [(i, retention) for i in range(count)]
    with mp.get_context("fork").Pool(min(count, jobs), _initialize, (objects, score)) as pool:
        return pool.map(_worker, tasks, chunksize=4)


if __name__ == "__main__":
    single_thread()
    from .evaluate import evaluate
    from .ablation import ablation
    from .timing import timing

    arguments, points = settings("Run the BPV benchmark, ablations and paired timing study.")
    evaluate(arguments, points)
    ablation(arguments, points)
    timing(arguments, points)
