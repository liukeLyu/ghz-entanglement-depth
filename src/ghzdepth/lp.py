"""The cut-covering linear program and the exact threshold x*_k(N).

For noisy GHZ, rho(x) = x |GHZ_N><GHZ_N| + (1 - x) I / 2^N is k-producible iff x <= x*_k(N) with

    x*_k(N) = 2 Y* / (2^N + 2 Y*),

where Y*(N, k) is the common optimum of a linear program (not a semidefinite program):

    (P)  Y* = max sum_pi beta_pi   s.t. sum_{pi owning A} beta_pi <= 1 for every cut A,  beta >= 0
    (D)  Y* = min sum_A  y_A       s.t. sum_{A owned by pi} y_A   >= 1 for every partition pi,  y >= 0

over cuts A and allowed partitions pi (>= 2 blocks, all of size <= k). A dual y gives the witness
(see ``ghzdepth.witness``); a primal beta gives the k-producible decomposition (see
``ghzdepth.decomposition``).

Averaging over site permutations keeps an optimum optimal, so y depends only on the cut size s and
beta only on the partition shape lambda. This gives the symmetric LP

    (D_sym)  Y* = min sum_s N_s y_s       s.t. sum_s n_lambda(s) y_s >= 1 for every shape lambda,
    (P_sym)  Y* = max sum_lambda B_lambda s.t. sum_lambda n_lambda(s) B_lambda <= N_s for every s,

with N_s the number of cuts of size s and B_lambda the total weight on shape lambda (spread
uniformly over its partitions). Only maximal shapes are needed (``maximal_shapes``).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, overload

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from .combinatorics import cut_counts, maximal_shapes, n_cuts, owned_cuts, set_partitions
from .exact import exact_covering_lp


@dataclass(frozen=True)
class FullLPResult:
    """Solution of (P) and (D) over all cuts and partitions (floats from HiGHS).

    Y: the optimum Y*.
    y: shape (2^(N-1) - 1,), dual weight per cut, indexed as in ``ghzdepth.combinatorics``.
    beta: shape (len(partitions),), primal weight per partition.
    partitions: the partitions, each a tuple of block masks (site 0 = most significant bit).
    """

    N: int
    k: int
    Y: float
    y: NDArray[np.float64]
    beta: NDArray[np.float64]
    partitions: list[tuple[int, ...]]


@dataclass(frozen=True)
class SymmetricLPResult:
    """Solution of the symmetric LP over cut sizes and maximal partition shapes.

    Y: the optimum Y* (``Fraction`` if exact, else float).
    y: {s: y_s} for s = 1 .. N // 2, the dual weight of each single cut of smaller side s.
    beta: {shape: B_lambda}, total primal weight on each shape (only nonzero entries).
    exact: True if (y, beta) is a rational certificate verified in exact arithmetic: y >= 0
        covers every maximal shape, beta >= 0 satisfies every size constraint, and both have the
        objective Y.
    """

    N: int
    k: int
    Y: Fraction | float
    y: dict[int, Fraction | float]
    beta: dict[tuple[int, ...], Fraction | float]
    exact: bool


def _check_nk(n: int, k: int) -> None:
    if n < 2 or not 1 <= k <= n - 1:
        raise ValueError(f"need N >= 2 and 1 <= k <= N - 1, got N={n}, k={k}")


def full_lp(N: int, k: int, maximal_only: bool = False) -> FullLPResult:
    """Solve (P) and (D) over every cut and every allowed set partition, without symmetry reduction.

    The number of partitions grows like the Bell number, so this is practical for N <= 10
    (N = 10: 115 974 partitions, a few seconds); N = 11-12 is feasible only for small k or with
    ``maximal_only=True``, which keeps only maximal partitions (no two blocks mergeable). That
    restriction leaves (D) unchanged and hence Y* unchanged. Use ``symmetric_lp`` beyond that.
    """
    _check_nk(N, k)
    parts = [p for p in set_partitions(N, k) if not maximal_only or _is_maximal(p, k)]
    cols = [owned_cuts(p, N) for p in parts]
    n_cut = (1 << (N - 1)) - 1
    indptr = np.cumsum([0] + [len(c) for c in cols])
    M = csc_matrix((np.ones(indptr[-1]), np.concatenate(cols), indptr), shape=(n_cut, len(parts)))
    # (D): min 1^T y  s.t.  M^T y >= 1, y >= 0; the multipliers of M^T y >= 1 solve (P)
    res = linprog(np.ones(n_cut), A_ub=-M.T.tocsr(), b_ub=-np.ones(len(parts)), bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    assert res.ineqlin is not None
    beta = np.maximum(-res.ineqlin.marginals, 0.0)
    return FullLPResult(N, k, float(res.fun), np.asarray(res.x), beta, parts)


def _is_maximal(blocks: tuple[int, ...], k: int) -> bool:
    s = sorted(b.bit_count() for b in blocks)
    return s[0] + s[1] > k


def cover_matrix(N: int, k: int) -> NDArray[np.float64]:
    """Shape (number of maximal shapes, N // 2): entry [j, s-1] = n_lambda_j(s) as floats."""
    return np.array([cut_counts(sh, N) for sh in maximal_shapes(N, k)], dtype=float)


def best_cover(N: int, k: int, g: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
    """min_y sum_s y_s g_s over symmetric coverings y (y_s >= 0 per cut of size s), in floats.

    g: shape (N // 2,), nonnegative cost per size class. Returns (value, y) with y of shape (N // 2,).
    The float solution is rescaled by its smallest coverage, so y covers every maximal shape up to
    rounding of the dot products, and the value is an upper bound on the true minimum.
    """
    A = cover_matrix(N, k)
    gg = np.maximum(np.asarray(g, dtype=float), 0.0)
    cmax = np.maximum(A.max(axis=0), 1.0)  # z_s = y_s cmax_s keeps all entries in [0, 1]
    cost = (gg + 1e-15 * max(gg.max(), 1e-300)) / cmax  # tiny tie-break keeps y finite where g_s = 0
    cost = cost / cost.max()
    for method in ("highs-ds", "highs-ipm", "highs"):
        res = linprog(cost, A_ub=-(A / cmax), b_ub=-np.ones(len(A)), bounds=(0, None), method=method)
        if res.status == 0:
            break
    if res.status != 0:
        raise RuntimeError(res.message)
    y = np.maximum(res.x, 0.0) / cmax
    y = y / min((A @ y).min(), 1.0)
    return float(y @ gg), y


def symmetric_lp(N: int, k: int, exact: bool = False) -> SymmetricLPResult:
    """Solve the symmetric LP for Y*(N, k) over cut sizes and maximal partition shapes.

    Fast for every N up to 62 (at most a few hundred maximal shapes; cut counts must fit in int64
    for the float pre-solve). With ``exact=True`` an exact revised simplex in ``fractions.Fraction``
    returns rational (y, beta), and the certificate (primal feasible, dual feasible, equal
    objectives) is checked in exact arithmetic before returning.
    """
    _check_nk(N, k)
    shapes = maximal_shapes(N, k)
    h = N // 2
    Ns = [n_cuts(N, s) for s in range(1, h + 1)]
    A = cover_matrix(N, k)
    cmax = np.maximum(A.max(axis=0), 1.0)
    c = np.array(Ns, dtype=float) / cmax
    sc = c.max()
    res = linprog(c / sc, A_ub=-(A / cmax), b_ub=-np.ones(len(A)), bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    yf = res.x / cmax
    Bf = np.maximum(-res.ineqlin.marginals, 0.0) * sc
    if not exact:
        return SymmetricLPResult(
            N,
            k,
            float(res.fun * sc),
            {s: float(yf[s - 1]) for s in range(1, h + 1)},
            {shapes[j]: float(Bf[j]) for j in range(len(shapes)) if Bf[j] > 1e-12},
            exact=False,
        )
    counts = [cut_counts(sh, N) for sh in shapes]
    warm = [int(j) for j in np.argsort(-Bf) if Bf[j] > 1e-12]
    Y, y, B = exact_covering_lp(counts, Ns, warm)
    beta: dict[tuple[int, ...], Fraction | float] = {shapes[j]: v for j, v in B.items()}
    return SymmetricLPResult(N, k, Y, {s: y[s - 1] for s in range(1, h + 1)}, beta, exact=True)


@overload
def threshold(N: int, k: int, exact: Literal[True]) -> Fraction: ...
@overload
def threshold(N: int, k: int, exact: Literal[False] = ...) -> float: ...
def threshold(N: int, k: int, exact: bool = False) -> Fraction | float:
    """GHZ weight x*_k(N) = 2Y*/(2^N + 2Y*): rho(x) is k-producible iff x <= x*. Noise threshold p* = 1 - x*.

    ``exact=True`` returns a ``Fraction`` backed by a verified rational LP certificate.
    """
    Y = symmetric_lp(N, k, exact=exact).Y
    return 2 * Y / (2**N + 2 * Y)
