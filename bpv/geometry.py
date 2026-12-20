"""Geometry shared by the two directional fits and the midpoint check."""

from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree


class Cloud(NamedTuple):
    xyz: np.ndarray
    tree: cKDTree
    spacing: float
    normals: np.ndarray


def apply_T(T, points):
    """Apply a homogeneous rigid transform to an array of XYZ rows."""
    return points @ T[:3, :3].T + T[:3, 3]


def is_rigid(T):
    """Check homogeneous coordinates and a proper, orthogonal rotation."""
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False
    R = T[:3, :3]
    return (
        abs(np.linalg.det(R) - 1.0) < 1e-4
        and np.max(np.abs(R.T @ R - np.eye(3))) < 1e-4
        and np.max(np.abs(T[3] - [0, 0, 0, 1])) < 1e-9
    )


def prepare(points, neighbors, T=None):
    """Estimate spacing and PCA normals with a single neighborhood query."""
    xyz = np.ascontiguousarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < neighbors or not np.isfinite(xyz).all():
        raise ValueError(f"Expected at least {neighbors} finite XYZ rows, got shape {xyz.shape}.")
    if T is not None:
        xyz = np.ascontiguousarray(apply_T(T, xyz))
    tree = cKDTree(xyz)
    distances, indices = tree.query(xyz, k=neighbors)
    # Index zero is the query point itself.
    spacing = np.median(np.sqrt(0.5 * (distances[:, 3] ** 2 + distances[:, 4] ** 2)))
    if not np.isfinite(spacing) or spacing <= 0 or not np.isfinite(distances[:, -1]).all():
        raise ValueError("Cloud must have finite, positive point spacing.")
    local = xyz[indices]
    local -= local.mean(axis=1, keepdims=True)
    normals = np.linalg.eigh(local.transpose(0, 2, 1) @ local)[1][:, :, 0]
    return Cloud(xyz, tree, spacing, np.ascontiguousarray(normals))
