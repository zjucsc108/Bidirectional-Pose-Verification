"""Rigid pose errors and success rates as defined in Sections V-A and V-B."""

import numpy as np


def pose_errors(T, truth):
    """Rotation error in degrees and translation error in normalized model units."""
    if T is None:
        return np.nan, np.nan
    T, truth = np.asarray(T), np.asarray(truth)
    trace = np.sum(T[..., :3, :3] * truth[..., :3, :3], axis=(-2, -1))
    rre = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    rte = np.linalg.norm(T[..., :3, 3] - truth[..., :3, 3], axis=-1)
    return rre, rte


def success(rre, rte):
    """Strict upper bounds with the paper's numerical tolerance at the boundary."""
    return (np.asarray(rre) < 5 - 1e-9) & (np.asarray(rte) < 0.05 - 1e-12)


def point_rmse(source, T, truth):
    """Root mean squared distance between the same points under two poses."""
    if T is None:
        return np.nan
    predicted = source @ T[:3, :3].T + T[:3, 3]
    reference = source @ truth[:3, :3].T + truth[:3, 3]
    return np.sqrt(np.mean(np.sum((predicted - reference) ** 2, axis=1)))


def summarize(rre, rte, initial_ok=None, rmse=None):
    """All trials count for SR. Means include every finite pose, even failures."""
    rre, rte = np.asarray(rre), np.asarray(rte)
    if rre.ndim != 1 or rre.shape != rte.shape or not len(rre):
        raise ValueError("Expected one pair of errors per trial")
    valid = np.isfinite(rre) & np.isfinite(rte)
    ok = valid & success(rre, rte)
    row = dict(
        n=len(ok),
        valid=int(valid.sum()),
        success=int(ok.sum()),
        sr=100 * ok.mean(),
        mean_rre=rre[valid].mean() if valid.any() else np.nan,
        mean_rte=rte[valid].mean() if valid.any() else np.nan,
    )
    if initial_ok is not None:
        initial = np.asarray(initial_ok, dtype=bool)
        row.update(
            strict=100 * (valid & (rre < 2) & (rte < 0.02)).mean(),
            loose=100 * (valid & (rre < 10) & (rte < 0.10)).mean(),
            kept=100 * ok[initial].mean() if initial.any() else np.nan,
            repaired=100 * ok[~initial].mean() if (~initial).any() else np.nan,
        )
    if rmse is not None:
        row["mean_point_rmse"] = np.asarray(rmse)[valid].mean() if valid.any() else np.nan
    return row
