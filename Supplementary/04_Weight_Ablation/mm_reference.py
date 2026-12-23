"""High-precision MM labels for the direct-truth control."""

import numpy as np
from scipy.integrate import solve_ivp

K1 = 100.0
KM1 = 10.0
K2 = 1.0
RTOL = 2e-11
ATOL = 1e-11


def _rhs(_time: float, y: np.ndarray) -> np.ndarray:
    e, s, c, _p = y
    binding = K1 * e * s
    return np.array((-binding + (KM1 + K2) * c, -binding + KM1 * c, binding - (KM1 + K2) * c, K2 * c))


def _jacobian(_time: float, y: np.ndarray) -> np.ndarray:
    e, s, _c, _p = y
    return np.array(
        (
            (-K1 * s, -K1 * e, KM1 + K2, 0.0),
            (-K1 * s, -K1 * e, KM1, 0.0),
            (K1 * s, K1 * e, -(KM1 + K2), 0.0),
            (0.0, 0.0, K2, 0.0),
        )
    )


def _solve(initial: np.ndarray, t_start: float, t_end: float, method: str):
    solution = solve_ivp(
        _rhs,
        (t_start, t_end),
        initial,
        method=method,
        rtol=RTOL,
        atol=ATOL,
        jac=_jacobian,
        dense_output=True,
    )
    if not solution.success or solution.sol is None:
        raise RuntimeError(f"{method} integration failed: {solution.message}")
    return solution
