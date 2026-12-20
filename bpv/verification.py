"""Midpoint fusion and attenuation of weakly supported corrections."""

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import apply_T


def combine(F, B):
    """Midpoint of two poses, both expressed from source to target."""
    M = np.eye(4)
    relative = Rotation.from_matrix(B[:3, :3] @ F[:3, :3].T)
    halfway = Rotation.from_rotvec(0.5 * relative.as_rotvec())
    M[:3, :3] = halfway.as_matrix() @ F[:3, :3]
    M[:3, 3] = 0.5 * (F[:3, 3] + B[:3, 3])
    return M


def support(source, target, M, gate):
    """Mean fraction of points within a spacing-scaled nearest-neighbor gate."""
    forward = target.tree.query(apply_T(M, source.xyz))[0]
    reverse = source.tree.query(apply_T(np.linalg.inv(M), target.xyz))[0]
    return 0.5 * (
        np.mean(forward < gate * target.spacing) + np.mean(reverse < gate * source.spacing)
    )


def closure(x, y, F, B):
    """RMS disagreement between both fits on both clouds, in input units."""

    def discrepancy(points, U, V):
        difference = apply_T(U, points) - apply_T(V, points)
        return np.mean(np.sum(difference**2, axis=1))

    forward = discrepancy(x, F, B)
    reverse = discrepancy(y, np.linalg.inv(F), np.linalg.inv(B))
    return np.sqrt(0.5 * (forward + reverse))


def damping(rho, d, threshold=0.5):
    """Fraction of the midpoint step retained for normalized disagreement d."""
    return 1.0 / (1.0 + max(0.0, 1.0 - rho / threshold) * d**2)


def step(M, alpha):
    """Scale the rotation vector and translation of a correction once."""
    T = np.eye(4)
    rotation = Rotation.from_matrix(M[:3, :3]).as_rotvec()
    T[:3, :3] = Rotation.from_rotvec(alpha * rotation).as_matrix()
    T[:3, 3] = alpha * M[:3, 3]
    return T
