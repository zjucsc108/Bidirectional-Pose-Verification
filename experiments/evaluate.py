"""Evaluate the full method (Table I) and measure registration latency (Table III)."""

from pathlib import Path
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments._common import single_thread

    single_thread()

import numpy as np

from bpv import refine
from experiments._common import run_trials, settings, write_rows
from experiments.dataset import PROTOCOL, trial
from experiments.metrics import point_rmse, pose_errors, success, summarize


def _score(source, target, truth):
    # The timer includes point preprocessing and both fits, but no I/O,
    # pair generation, error computation or logging.
    start = time.perf_counter_ns()
    try:
        pose, _ = refine(source, target)
    except (ArithmeticError, np.linalg.LinAlgError):
        pose = None
    elapsed = (time.perf_counter_ns() - start) / 1e6
    rre, rte = pose_errors(pose, truth)
    initial_ok = success(*pose_errors(np.eye(4), truth))
    return rre, rte, initial_ok, point_rmse(source, pose, truth), elapsed


def _summary(retention, scores):
    rre, rte, initial, rmse, _ = zip(*scores)
    return {"retention": retention, **summarize(rre, rte, initial, rmse)}


def evaluate(args, objects):
    rows, all_scores = [], []
    jobs = args.jobs if args.accuracy_only else 1
    for retention in PROTOCOL["retentions"]:
        print(f"Evaluating {retention}% retention with {jobs} worker(s)...", flush=True)
        if not args.accuracy_only:
            # Warm up on the first four pairs, then measure the full set.
            for i in range(PROTOCOL["warmups"]):
                source, target, _ = trial(objects, i, retention)
                refine(source, target)
        scores = run_trials(objects, retention, args.limit, jobs, _score)
        all_scores.extend(scores)
        rows.append(_summary(retention, scores))
        print(f"SR {rows[-1]['sr']:.2f}%", flush=True)

    pooled = _summary("pooled", all_scores)
    print(f"Pooled SR {pooled['sr']:.2f}% ({pooled['success']}/{pooled['n']})", flush=True)
    write_rows(args, "accuracy.csv", [*rows, pooled])
    if not args.accuracy_only:
        # A pooled percentile must be taken over all individual trials.
        elapsed = np.array([score[-1] for score in all_scores])
        write_rows(
            args,
            "latency.csv",
            [
                dict(
                    method="Ours",
                    device="CPU",
                    n=len(elapsed),
                    mean_ms=elapsed.mean(),
                    median_ms=np.median(elapsed),
                    p90_ms=np.quantile(elapsed, 0.90),
                )
            ],
        )


if __name__ == "__main__":
    evaluate(*settings(__doc__))
