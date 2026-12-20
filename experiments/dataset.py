"""Check the two ModelNet40 test files and generate paired partial views."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PROTOCOL = json.loads((CONFIGS / "benchmark.json").read_text(encoding="utf-8"))
TRIALS = PROTOCOL["objects"] * len(PROTOCOL["seeds"])


def _verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See docs/DATASET.md for the HDF5 download.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Expected {expected}, got {digest.hexdigest()}. "
            "Use the unmodified 2,048-point HDF5 release linked in docs/DATASET.md."
        )


def load_test(data_root):
    """Return held-out points, labels and keys in file and row order."""
    import h5py

    root = Path(data_root).expanduser()
    if (root / PROTOCOL["dataset"]).is_dir():
        root = root / PROTOCOL["dataset"]
    lo, hi = PROTOCOL["test_classes"]
    clouds, labels, keys = [], [], []
    for name, expected in sorted(PROTOCOL["sha256"].items()):
        path = root / name
        _verify(path, expected)
        with h5py.File(path, "r") as file:
            if "data" not in file or "label" not in file:
                raise ValueError(f"Expected data and label arrays in {path}")
            data = file["data"]
            if data.shape[1:] != (2048, 3) or file["label"].shape != (len(data), 1):
                raise ValueError(f"Unexpected point or label dimensions in {path}")
            y = file["label"][:, 0].astype(int)
            ids = np.flatnonzero((y >= lo) & (y <= hi))
            clouds.append(data[ids].astype(np.float64))
            labels.extend(y[ids])
            keys.extend(f"{path.stem}_{i}" for i in ids)

    points = np.concatenate(clouds)
    if (
        len(points) != PROTOCOL["objects"]
        or set(labels) != set(range(lo, hi + 1))
        or not np.isfinite(points).all()
    ):
        raise ValueError("The test split does not match configs/benchmark.json")
    return points, np.array(labels), keys


def make_pair(points, index, seed, retention):
    """Generate source, target and source-to-target pose for one object.

    The object index refers to the filtered test split. Reusing the draws
    across retention percentages keeps the views nested and motion identical.
    """
    rng = np.random.default_rng(seed + PROTOCOL["test_offset"] + index)
    p = np.asarray(points, dtype=np.float64)[rng.permutation(2048)]
    u, v = rng.normal(size=(2, 3))
    noise = rng.normal(size=(2048, 3))
    axis, t = rng.normal(size=(2, 3))
    axis /= np.linalg.norm(axis)
    t *= rng.uniform(0, PROTOCOL["max_translation"]) / np.linalg.norm(t)
    angle = rng.uniform(0, PROTOCOL["max_rotation_deg"])
    k = round(1024 * retention / 100)

    def crop(start, direction):
        scores = p @ direction
        ids = start + np.argsort(scores[start : start + 1024])[-k:]
        clip = PROTOCOL["noise_clip"]
        return p[ids] + np.clip(PROTOCOL["noise_sigma"] * noise[ids], -clip, clip)

    x, y = crop(0, u), crop(1024, v)
    perturbation = np.eye(4)
    perturbation[:3, :3] = Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix()
    perturbation[:3, 3] = t
    x = x @ perturbation[:3, :3].T + t
    return x, y, np.linalg.inv(perturbation)


def trial(points, position, retention):
    """Trials are ordered by seed, then by test object."""
    repeat, index = divmod(position, len(points))
    return make_pair(points[index], index, PROTOCOL["seeds"][repeat], retention)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        xyz, labels, _ = load_test(args.data_root)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"SHA-256 verified. Loaded {len(xyz)} objects in classes "
        f"{labels.min()}–{labels.max()}, {xyz.shape[1]} points each."
    )
