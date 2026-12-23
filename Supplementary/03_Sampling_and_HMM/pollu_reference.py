"""POLLUTION benchmark, numerical reference and operational fast-mode cutoff."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def rate_constants() -> np.ndarray:
    """Original POLLU 25-reaction constants, in their original order."""
    return np.array(
        [
            3.5,
            50.0,
            1e4,
            0.05,
            0.05,
            2e4,
            0.005,
            5e4,
            2e4,
            1e5,
            0.5,
            2e4,
            0.3,
            1e4,
            1e6,
            0.01,
            2.0,
            5e5,
            2e6,
            3e3,
            3.0,
            8.0,
            5.0,
            3e3,
            5.0,
        ],
        dtype=np.float64,
    )


def initial_conditions() -> np.ndarray:
    """The single original Teacher training condition, unperturbed."""
    return np.array(
        [
            500.0,
            2000.0,
            100.0,
            500.0,
            200.0,
            100.0,
            1000.0,
            500.0,
            100.0,
            50.0,
            200.0,
            50.0,
            100.0,
            80.0,
            30.0,
            100.0,
            50.0,
            200.0,
            100.0,
            50.0,
        ],
        dtype=np.float64,
    )


def pollu_rhs(t: float, y: np.ndarray, k: np.ndarray | None = None) -> np.ndarray:
    """Original 20-dimensional mass-action RHS, including its nonnegative guard."""
    del t
    if k is None:
        k = rate_constants()
    z = np.maximum(y, 0.0)
    r = np.array(
        [
            k[0] * z[0],
            k[1] * z[1] * z[3],
            k[2] * z[4] * z[1],
            k[3] * z[6],
            k[4] * z[6],
            k[5] * z[6] * z[5],
            k[6] * z[8],
            k[7] * z[8] * z[5],
            k[8] * z[10] * z[1],
            k[9] * z[10] * z[0],
            k[10] * z[12],
            k[11] * z[9] * z[1],
            k[12] * z[13],
            k[13] * z[0] * z[5],
            k[14] * z[2],
            k[15] * z[3],
            k[16] * z[3],
            k[17] * z[15],
            k[18] * z[15],
            k[19] * z[16] * z[5],
            k[20] * z[18],
            k[21] * z[18],
            k[22] * z[0] * z[3],
            k[23] * z[18] * z[0],
            k[24] * z[19],
        ],
        dtype=np.float64,
    )
    return _stoichiometric_derivatives(r)


def _stoichiometric_derivatives(r: np.ndarray) -> np.ndarray:
    dy = np.empty(20, dtype=np.float64)
    dy[0] = -r[0] - r[9] - r[13] - r[22] - r[23] + r[1] + r[2] + r[8] + r[10] + r[11] + r[21] + r[24]
    dy[1] = -r[1] - r[2] - r[8] - r[11] + r[0] + r[20]
    dy[2] = -r[14] + r[0] + r[16] + r[18] + r[21]
    dy[3] = -r[1] - r[15] - r[16] - r[22] + r[14]
    dy[4] = -r[2] + 2 * r[3] + r[5] + r[6] + r[12] + r[19]
    dy[5] = -r[5] - r[7] - r[13] - r[19] + r[2] + 2 * r[17]
    dy[6] = -r[3] - r[4] - r[5] + r[12]
    dy[7] = r[3] + r[4] + r[5] + r[6]
    dy[8] = -r[6] - r[7]
    dy[9] = -r[11] + r[6] + r[8]
    dy[10] = -r[8] - r[9] + r[7] + r[10]
    dy[11] = r[8]
    dy[12] = -r[10] + r[9]
    dy[13] = -r[12] + r[11]
    dy[14] = r[13]
    dy[15] = -r[17] - r[18] + r[15]
    dy[16] = -r[19]
    dy[17] = r[19]
    dy[18] = -r[20] - r[21] - r[23] + r[22] + r[24]
    dy[19] = -r[24] + r[23]
    return dy


REACTION_REACTANTS = (
    (0,),
    (1, 3),
    (4, 1),
    (6,),
    (6,),
    (6, 5),
    (8,),
    (8, 5),
    (10, 1),
    (10, 0),
    (12,),
    (9, 1),
    (13,),
    (0, 5),
    (2,),
    (3,),
    (3,),
    (15,),
    (15,),
    (16, 5),
    (18,),
    (18,),
    (0, 3),
    (18, 0),
    (19,),
)
STOICHIOMETRY = np.column_stack([_stoichiometric_derivatives(row) for row in np.eye(25)])


def pollu_solver_jacobian(t: float, y: np.ndarray) -> np.ndarray:
    """Analytic RHS derivative for robust integration of vanishing species."""
    del t
    z = np.maximum(y, 0.0)
    k = rate_constants()
    rates_jacobian = np.zeros((25, 20))
    for reaction, reactants in enumerate(REACTION_REACTANTS):
        for column, species in enumerate(reactants):
            other = reactants[:column] + reactants[column + 1 :]
            rates_jacobian[reaction, species] += (
                k[reaction] * np.prod(z[list(other)]) * (y[species] >= 0.0)
            )
    return STOICHIOMETRY @ rates_jacobian


def initial_projection(scale):
    jac = pollu_solver_jacobian(1e-12, initial_conditions())
    matrix = jac * scale[None, :] / scale[:, None]
    eigenvalues, vectors = np.linalg.eig(matrix)
    rates = -eigenvalues.real
    nonzero_cutoff = 1e-10 * np.max(np.abs(eigenvalues))
    retained = np.sort(rates[rates > nonzero_cutoff])[::-1]
    ratios = retained[:-1] / retained[1:]
    split = int(np.argmax(ratios)) + 1
    cutoff = float(np.sqrt(retained[split - 1] * retained[split]))
    fast = rates > cutoff
    complex_projection = vectors[:, fast] @ np.linalg.inv(vectors)[fast, :]
    if np.max(abs(complex_projection.imag)) > 1e-8:
        raise ValueError("Unpaired/complex projection")
    projector = complex_projection.real
    np.testing.assert_allclose(projector @ projector, projector, atol=2e-10, rtol=2e-10)
    commutator = projector @ matrix - matrix @ projector
    relative_commutator = np.linalg.norm(commutator, ord=np.inf) / (
        np.linalg.norm(matrix, ord=np.inf) * max(1.0, np.linalg.norm(projector, ord=np.inf))
    )
    if relative_commutator > 1e-10:
        raise ValueError("Initial spectral projector does not commute with the scaled Jacobian")
    return (
        matrix,
        eigenvalues,
        projector,
        {
            "n_fast_modes": int(fast.sum()),
            "decay_rate_cutoff": cutoff,
            "numerical_zero_cutoff": float(nonzero_cutoff),
            "largest_stable_decay_rate_gap": float(ratios[split - 1]),
            "eigenvector_condition_number": float(np.linalg.cond(vectors)),
            "projector_idempotence_max_error": float(np.max(abs(projector @ projector - projector))),
            "projector_commutation_max_error": float(
                np.max(abs(projector @ matrix - matrix @ projector))
            ),
            "projector_commutation_relative_error": float(relative_commutator),
        },
    )


def reference(times):
    """Return independent midpoint values, species scales and the 1% cutoff."""
    initial = initial_conditions()
    solution = solve_ivp(
        pollu_rhs,
        (times[0], times[-1]),
        initial,
        method="Radau",
        jac=pollu_solver_jacobian,
        rtol=2e-11,
        atol=1e-10,
        dense_output=True,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    mid = np.exp((np.log(times[:-1]) + np.log(times[1:])) / 2)
    truth = solution.sol(mid).T
    scale = np.abs(solution.sol(np.r_[times[0], mid, times[-1]])).max(1)
    scale = np.maximum(scale, 1e-12 * scale.max())
    _, _, projector, diag = initial_projection(scale)
    assert diag["n_fast_modes"] == 12

    def speed(y):
        return np.linalg.norm(projector @ (pollu_rhs(0.0, y) / scale))

    threshold = 0.01 * speed(initial)
    check = np.unique(np.r_[np.logspace(-12, 4, 40001), solution.t])
    speeds = np.array([speed(y) for y in solution.sol(check).T])
    i = np.flatnonzero(speeds > threshold)[-1]
    u = brentq(lambda u: speed(solution.sol(10**u)) - threshold, *np.log10(check[i : i + 2]), xtol=1e-13)
    return mid, truth, scale, 10**u
