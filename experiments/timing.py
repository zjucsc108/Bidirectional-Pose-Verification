"""Time the paired early-stop control in Section V-D (separate from Table III)."""

from pathlib import Path
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments._common import single_thread

    single_thread()

import numpy as np

from bpv import refine
from experiments._common import ablation_config, settings, write_rows
from experiments.dataset import PROTOCOL, trial


def timing(args, objects):
    if args.accuracy_only:
        return
    config = ablation_config()
    rng = np.random.default_rng(config["timing_order_seed"])
    warmups = PROTOCOL["warmups"]
    count = min(config["timing_trials"], args.limit)
    rows = []
    for retention in config["retentions"]:
        times = {"off": [], "on": []}
        for i in range(warmups + count):
            x, y, _ = trial(objects, i, retention)
            # Retain the order of the two runs from the original randomized
            # three-way protocol. The third, non-reuse control is omitted.
            for method in rng.permutation(["non_reuse", "off", "on"]):
                if method == "non_reuse":
                    continue
                tolerance = 0.0 if method == "off" else None
                start = time.perf_counter_ns()
                refine(x, y, tol=tolerance)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if i >= warmups:
                    times[method].append(elapsed)
        for method, samples in times.items():
            rows.append(
                dict(
                    retention=retention,
                    early_stop=method,
                    n=count,
                    median_ms=np.median(samples),
                    mean_ms=np.mean(samples),
                    p90_ms=np.quantile(samples, 0.90),
                )
            )
        print(
            f"{retention}% median latency (off/on) "
            f"{np.median(times['off']):.2f} / {np.median(times['on']):.2f} ms",
            flush=True,
        )
    write_rows(args, "early_stop.csv", rows)


if __name__ == "__main__":
    timing(*settings(__doc__))
