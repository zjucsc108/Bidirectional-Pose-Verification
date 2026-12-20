"""Public API for local registration and the eight component ablations."""

import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .geometry import is_rigid, prepare
from .verification import closure, combine, damping, step, support


_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = json.loads((_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
_GATE = _CONFIG["spatial_gate"]
_THRESHOLD = _CONFIG["support_threshold"]
_TOL = _CONFIG["tolerance"]
_NEIGHBORS = _CONFIG["normal_neighbors"]
_SCALES = (_CONFIG["nu_begin_k"], _CONFIG["nu_end_k"])
# FR-ICP needs seven points to initialize the target's Welsch scale.
if not (
    isinstance(_NEIGHBORS, int)
    and _NEIGHBORS >= 7
    and 0 < _THRESHOLD <= 1
    and _TOL >= 0
    and min(_GATE, *_SCALES) > 0
    and np.isfinite([_GATE, _TOL, *_SCALES]).all()
):
    raise ValueError("Invalid settings in configs/default.json.")


@lru_cache(maxsize=1)
def _native_fit():
    """Load the compiled directional solver on first use."""
    try:
        library = ct.CDLL(str(_ROOT / "build" / "fast.so"))
    except OSError as exc:
        raise RuntimeError("Run 'bash build.sh' in the repository root to build BPV.") from exc
    array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    library.bpv_fit.argtypes = (
        [ct.c_int] * 2 + [array] * 4 + [ct.c_double] * 4 + [array, ct.POINTER(ct.c_int)]
    )
    library.bpv_fit.restype = ct.c_int
    return library.bpv_fit


def _fit(source, target, gate, tolerance):
    pose = np.empty((4, 4))
    iterations = ct.c_int()
    status = _native_fit()(
        len(source.xyz),
        len(target.xyz),
        source.xyz,
        target.xyz,
        source.normals,
        target.normals,
        gate,
        tolerance,
        *_SCALES,
        pose,
        ct.byref(iterations),
    )
    if status != 0 or not is_rigid(pose):
        raise ArithmeticError(f"Directional registration produced no valid pose (status {status}).")
    return pose, iterations.value


def _bidirectional(x, y, gate, tolerance):
    F, nf = _fit(x, y, gate, tolerance)
    reverse, nb = _fit(y, x, gate, tolerance)
    B = np.linalg.inv(reverse)
    return F, B, combine(F, B), nf + nb


def _verify(x, y, F, B, M):
    rho = support(x, y, M, _GATE)
    if rho >= _THRESHOLD:
        return M, rho, 1.0
    d = closure(x.xyz, y.xyz, F, B) / (0.5 * (x.spacing + y.spacing))
    alpha = damping(rho, d, _THRESHOLD)
    return step(M, alpha), rho, float(alpha)


def refine(source, target, T0=None, tol=None):
    """Refine a coarse source-to-target alignment.

    Both inputs contain XYZ rows with at least 16 points each by default.
    T0 is a 4x4 initial rigid transform, with identity as the default.
    tol overrides the displacement tolerance. Set it to zero to disable
    that stopping test while retaining the original FR-ICP stopping test.

    Return (T, info) with the full source-to-target transform, the total
    iteration count of both fits and the retained correction fraction.
    """
    if T0 is not None:
        T0 = np.asarray(T0, dtype=np.float64)
        if not is_rigid(T0):
            raise ValueError("T0 must be a finite 4x4 rigid transform.")
    tol = _TOL if tol is None else float(tol)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative.")
    x = prepare(source, _NEIGHBORS, T0)
    y = prepare(target, _NEIGHBORS)
    F, B, midpoint, iterations = _bidirectional(x, y, _GATE, tol)
    correction, _, alpha = _verify(x, y, F, B, midpoint)
    T = correction if T0 is None else correction @ T0
    return T, {"iterations": iterations, "alpha": alpha}


def variants(source, target, *, return_iterations=False):
    """Compute the eight Table II poses with a common identity initialization.

    Reuse the same ungated and gated fits in all rows that share them.
    The two fallback rows use the support of the undamped gated midpoint.
    """
    x = prepare(source, _NEIGHBORS)
    y = prepare(target, _NEIGHBORS)
    forward, _, midpoint, _ = _bidirectional(x, y, 0.0, 0.0)
    gated_forward, gated_backward, joint, full_count = _bidirectional(x, y, _GATE, 0.0)
    damped, rho, _ = _verify(x, y, gated_forward, gated_backward, joint)
    F, B, M, fast_count = _bidirectional(x, y, _GATE, _TOL)
    verified, _, _ = _verify(x, y, F, B, M)
    poses = {
        "core": forward,
        "space": gated_forward,
        "bidir": midpoint,
        "joint": joint,
        "hard30": np.eye(4) if rho < 0.30 else joint.copy(),
        "hard50": np.eye(4) if rho < 0.50 else joint.copy(),
        "v1": damped,
        "fast": verified,
    }
    if return_iterations:
        return poses, {"v1": full_count, "fast": fast_count}
    return poses
