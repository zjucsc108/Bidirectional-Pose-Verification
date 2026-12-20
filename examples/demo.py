"""Register two synthetic partial observations. No dataset or weights required."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bpv import refine
from bpv.geometry import apply_T


def make_example(seed=7):
    """Return two cropped views of an asymmetric surface and the true pose."""
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(1400, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    points *= [0.70, 0.41, 0.23]
    points[:, 2] += 0.27 * points[:, 0] ** 2 + 0.12 * points[:, 1]

    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_euler("xyz", [4, -3, 6], degrees=True).as_matrix()
    truth[:3, 3] = [0.028, -0.012, 0.017]
    source = points[points[:, 0] > -0.46]
    target = apply_T(truth, points[points[:, 1] < 0.29])
    source += rng.normal(0, 0.0015, source.shape)
    target += rng.normal(0, 0.0015, target.shape)
    return source, target, truth


def errors(pose, truth):
    delta = pose[:3, :3] @ truth[:3, :3].T
    return np.degrees(Rotation.from_matrix(delta).magnitude()), np.linalg.norm(
        pose[:3, 3] - truth[:3, 3]
    )


def plot_views(source, target, pose, path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Install matplotlib to use --plot.") from exc

    aligned = apply_T(pose, source)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8, 5),
        sharex=True,
        sharey="row",
        height_ratios=(1.0, 0.74),
        layout="constrained",
    )
    for column, (points, title) in enumerate(((source, "Initial"), (aligned, "Refined"))):
        axes[0, column].set_title(title)
        for axis, dim in zip(axes[:, column], (1, 2)):
            for cloud, color, name in (
                (target, "#158586", "Target"),
                (points, "#d8552f", "Source"),
            ):
                axis.scatter(
                    cloud[:, 0],
                    cloud[:, dim],
                    color=color,
                    s=3,
                    linewidths=0,
                    alpha=0.70,
                    label=name,
                )
            axis.set_aspect("equal", adjustable="box")
            axis.set_ylabel("yz"[dim - 1])
            axis.spines[["top", "right"]].set_visible(False)
        axes[1, column].set_xlabel("x")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncols=2,
        frameon=False,
        fontsize=10,
        markerscale=3,
        handletextpad=0.2,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Save a comparison figure using matplotlib")
    args = parser.parse_args()
    source, target, truth = make_example()
    pose, info = refine(source, target)
    print(f"Source points {len(source)}   Target points {len(target)}")
    print("Pose          Rotation error (deg)   Translation error")
    for name, transform in (("Initial", np.eye(4)), ("Refined", pose)):
        rre, rte = errors(transform, truth)
        print(f"{name:<10} {rre:16.4f} {rte:23.6f}")
    print(f"Iterations {info['iterations']}   Step fraction {info['alpha']:.4f}")
    print("Estimated source-to-target transform")
    print(np.array2string(pose, precision=6, suppress_small=True))
    if args.plot:
        plot_views(source, target, pose, args.plot)


if __name__ == "__main__":
    main()
