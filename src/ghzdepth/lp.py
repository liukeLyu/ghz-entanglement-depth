"""The cut-covering linear program and the exact threshold x*_k(N).

For noisy GHZ, rho(x) = x |GHZ_N><GHZ_N| + (1 - x) I / 2^N is k-producible iff x <= x*_k(N) with

    x*_k(N) = 2 Y* / (2^N + 2 Y*),

where Y*(N, k) is the common optimum of a linear program (not a semidefinite program):

    (P)  Y* = max sum_pi beta_pi   s.t. sum_{pi : A in pi} beta_pi <= 1 for every cut A,  beta >= 0
    (D)  Y* = min sum_A  y_A       s.t. sum_{A in pi} y_A           >= 1 for every partition pi,  y >= 0

over cuts A and allowed partitions pi (>= 2 blocks, all of size <= k); "A in pi" means the cut A belongs
to pi (A is a union of whole blocks of pi). A dual y gives the witness
(see ``ghzdepth.witness``); a primal beta gives the k-producible decomposition (see
``ghzdepth.decomposition``).

Averaging over site permutations keeps an optimum optimal, so y depends only on the cut size s and
beta only on the partition shape lambda. This gives the symmetric LP (paper, SM "Symmetric LP")

    (D_sym)  Y* = min sum_s nu_s ybar_s          s.t. sum_s n_lambda(s) ybar_s >= 1 for every shape lambda,
    (P_sym)  Y* = max sum_lambda betabar_lambda  s.t. sum_lambda n_lambda(s) betabar_lambda <= nu_s for every s,

with nu_s the number of cuts of size s, ybar_s the weight of each such cut, and betabar_lambda the total
weight on shape lambda (spread uniformly over its partitions). Only maximal shapes are needed (``maximal_shapes``).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, overload

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from .combinatorics import cut_counts, maximal_shape_rows, n_cuts, owned_cuts, set_partitions
import shutil
from math import lcm

from .exact import exact_covering_lp, soplex_covering_lp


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
    y: {s: ybar_s} for s = 1 .. N // 2, the dual weight of each single cut of smaller side s.
    beta: {shape: betabar_lambda}, total primal weight on each shape (only nonzero entries).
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
    return np.array([row for _, row in maximal_shape_rows(N, k)])


def exact_cover(
    N: int, k: int, cost: list[Fraction] | list[int], seed: int = 50, add: int = 50
) -> tuple[Fraction, list[Fraction], dict[tuple[int, ...], Fraction]]:
    """Exact min_y sum_s cost_s y_s over symmetric coverings, with its packing certificate.

    Cutting planes: an exact LP on a small active set of maximal shapes (SoPlex in exact rational
    mode if ``soplex`` is on PATH, else the built-in rational simplex ``exact_covering_lp``),
    separated over all maximal shapes (float coverage, then an exact recheck of
    every shape with coverage below 1 + 1e-6; float coverage has relative error < 1e-13, so no
    violated shape is missed). Returns (Y, y, B): y (index s - 1) covers every maximal shape, B
    packs the active shapes into the size constraints, and sum_s cost_s y_s = sum B = Y, so Y is
    the exact optimum. The optimum is supported on few shapes, so the active set stays small
    (about 250 shapes at N = 200).
    """
    Ns = [Fraction(c) for c in cost]
    pairs = list(maximal_shape_rows(N, k))
    shapes = [sh for sh, _ in pairs]
    R = np.array([row for _, row in pairs])  # float rows, built once
    del pairs
    exact_rows = R.max() < 2.0**53  # then every float entry is the exact integer count
    order = sorted(range(len(shapes)), key=lambda j: (shapes[j][0] - shapes[j][-1], -len(shapes[j])))
    active = order[:seed]
    use_soplex = shutil.which("soplex") is not None
    while True:
        counts = [_int_row(R, shapes, j, N, exact_rows) for j in active]
        try:
            if not use_soplex:
                raise FileNotFoundError
            Y, y, B = soplex_covering_lp(counts, Ns)
        except (FileNotFoundError, RuntimeError):  # no soplex, or it did not report optimal
            Y, y, B = exact_covering_lp(counts, Ns)  # type: ignore[arg-type]
        D = lcm(*(v.denominator for v in y))
        yi = [int(v * D) for v in y]  # coverage >= 1  <=>  sum_s a_s yi_s >= D, in integers
        cov = R @ np.array([float(v) for v in y])
        near = np.nonzero(cov < 1 + 1e-6)[0]
        viol = [j for j in near[np.argsort(cov[near])]
                if sum(a * b for a, b in zip(_int_row(R, shapes, j, N, exact_rows), yi, strict=True) if a) < D]
        if not viol:
            return Y, y, {shapes[active[j]]: v for j, v in B.items()}
        seen = set(active)
        active += [int(j) for j in viol[:add] if j not in seen]


def _int_row(R: NDArray[np.float64], shapes: list[tuple[int, ...]], j: int, N: int, exact_rows: bool) -> list[int]:
    """Integer cut counts of shape j: from the float row when exact, else recomputed with Python ints."""
    return [int(v) for v in R[j]] if exact_rows else cut_counts(shapes[j], N)


def best_cover(N: int, k: int, g: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
    """min_y sum_s y_s g_s over symmetric coverings y (y_s >= 0 per cut of size s), in floats.

    g: shape (N // 2,), nonnegative cost per size class. Returns (value, y) with y of shape (N // 2,).
    y covers every maximal shape (rescaled by its smallest coverage), so the value is always a
    valid upper bound. Optimality is checked against the packing bound from the LP duals; HiGHS
    drops matrix entries below ~1e-9 and the scaled coverage matrix spans many orders of
    magnitude at large N, so if the gap exceeds 1e-9 the exact solver ``exact_cover`` is used.
    """
    A = cover_matrix(N, k)
    gg = np.maximum(np.asarray(g, dtype=float), 0.0)
    cmax = np.maximum(A.max(axis=0), 1.0)  # z_s = y_s cmax_s keeps all entries in [0, 1]
    cost = (gg + 1e-15 * max(gg.max(), 1e-300)) / cmax  # tiny tie-break keeps y finite where g_s = 0
    cost = cost / cost.max()
    res = None
    for method in ("highs-ds", "highs-ipm", "highs"):
        res = linprog(cost, A_ub=-(A / cmax), b_ub=-np.ones(len(A)), bounds=(0, None), method=method)
        if res.status == 0:
            break
    if res is not None and res.status == 0:
        y = np.maximum(res.x, 0.0) / cmax
        y = y / min((A @ y).min(), 1.0)
        upper = float(y @ gg)
        if _packing_bound(A, gg, -res.ineqlin.marginals) >= upper * (1 - 1e-9):
            return upper, y
    Y, ye, _ = exact_cover(N, k, [Fraction(float(v)) for v in gg])
    return float(Y), np.array([float(v) for v in ye])


def _packing_bound(A: NDArray[np.float64], g: NDArray[np.float64], lam: NDArray[np.float64]) -> float:
    """Lower bound on min {g.y : A y >= 1, y >= 0} from multipliers lam >= 0, rescaled to be dual feasible."""
    lam = np.maximum(np.asarray(lam, dtype=float), 0.0)
    load = A.T @ lam
    if np.any((g <= 0) & (load > 0)):
        return 0.0
    ratio = np.max(load[g > 0] / g[g > 0], initial=0.0)
    return float(lam.sum() / ratio) if ratio > 0 else 0.0


def symmetric_lp(N: int, k: int, exact: bool = False) -> SymmetricLPResult:
    """Solve the symmetric LP for Y*(N, k) over cut sizes and maximal partition shapes.

    Always solved exactly (``exact_cover``: cutting planes with an exact rational LP), so the value
    is never a silent float failure. The hardest k takes about 0.1 s at N = 100, 3 s at N = 200 and
    2 min at N = 300 with SoPlex on PATH (slower with the built-in rational simplex).
    ``exact=True`` returns the rational certificate (y, beta) as ``Fraction``; otherwise floats.
    """
    _check_nk(N, k)
    h = N // 2
    Y, y, B = exact_cover(N, k, [n_cuts(N, s) for s in range(1, h + 1)])
    if exact:
        return SymmetricLPResult(N, k, Y, {s: y[s - 1] for s in range(1, h + 1)}, dict(B), exact=True)
    return SymmetricLPResult(
        N, k, float(Y), {s: float(y[s - 1]) for s in range(1, h + 1)}, {sh: float(v) for sh, v in B.items()}, exact=False
    )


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
