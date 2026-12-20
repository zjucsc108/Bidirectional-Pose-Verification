"""Reproduce the eight Table II variants at 40% and 70% retention."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments._common import single_thread

    single_thread()

import numpy as np

from bpv import variants
from experiments._common import ablation_config, run_trials, settings, write_rows
from experiments.metrics import pose_errors, summarize


def _score(source, target, truth):
    poses, iterations = variants(source, target, return_iterations=True)
    return {key: (*pose_errors(pose, truth), iterations.get(key)) for key, pose in poses.items()}


def ablation(args, objects):
    config = ablation_config()
    rows = []
    for retention in config["retentions"]:
        print(f"Ablating {retention}% retention with {args.jobs} worker(s)...", flush=True)
        scores = run_trials(objects, retention, args.limit, args.jobs, _score)
        for variant, name in config["variants"].items():
            rre, rte, iterations = zip(*(result[variant] for result in scores))
            summary = summarize(rre, rte)
            # Iteration means in Section V-D cover the whole test condition.
            mean_iterations = np.mean(iterations) if iterations[0] is not None else ""
            rows.append(
                dict(
                    retention=retention,
                    variant=variant,
                    name=name,
                    **summary,
                    mean_iterations=mean_iterations,
                )
            )
            print(f"  {name:23} SR {summary['sr']:5.2f}%", flush=True)
    write_rows(args, "ablation.csv", rows)


if __name__ == "__main__":
    ablation(*settings(__doc__))
