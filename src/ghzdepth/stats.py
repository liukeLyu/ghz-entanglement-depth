"""Certified depth at a confidence level, from shot counts per Hamming weight and a measured C.

V_k(g) is non-decreasing in every population, so replacing each population by an upper
confidence bound (holding simultaneously) and C by a lower one keeps the certificate valid at that
confidence. Low weights w < a and their partners N - w get individual one-sided Clopper-Pearson
bounds; the middle block of weights [a, N - a] gets one joint bound T on its total mass, which an
adversary may place anywhere inside it; C gets a Gaussian lower bound. All tests, and the values
of a tried, are combined by Bonferroni.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.stats import beta, norm

from .lp import cover_matrix
from .witness import size_costs


@dataclass(frozen=True)
class ConfidentDepth:
    """depth: certified depth (depth >= this) at confidence 1 - alpha. Other fields: the winning split."""

    depth: int
    alpha: float
    a: int | None = None
    T_up: float | None = None
    C_lo: float | None = None
    V: float | None = None


def cp_upper(x: float, n: float, alpha: float) -> float:
    """One-sided Clopper-Pearson upper bound on a binomial proportion (x successes in n trials)."""
    return 1.0 if x >= n else float(beta.ppf(1 - alpha, x + 1, n - x))


def blocked_value(N: int, k: int, g_low: NDArray[np.float64], a: int, T: float) -> float:
    """Upper bound on V_k for every distribution with g_s <= g_low[s-1] (s < a) and middle mass <= T.

    Solves min over coverings y and u >= y_s (s >= a) of sum_{s<a} y_s g_low_s + u T / 2, using that
    each middle g_s is at most (P_s + P_{N-s})/2 in either form. g_low: shape (N // 2,), entries
    s >= a ignored.
    """
    A = cover_matrix(N, k)
    h = N // 2
    nlow = a - 1
    cmax = np.maximum(A.max(axis=0), 1.0)
    cost = np.concatenate([np.asarray(g_low[:nlow], float), np.zeros(h - nlow)]) / cmax
    cost = np.concatenate([cost, [T / 2]])
    rows = [np.concatenate([-(A / cmax), np.zeros((len(A), 1))], axis=1)]
    for s in range(a, h + 1):  # y_s - u <= 0
        row = np.zeros(h + 1)
        row[s - 1], row[h] = 1.0 / cmax[s - 1], -1.0
        rows.append(row[None, :])
    A_ub = np.vstack(rows)
    b_ub = np.concatenate([-np.ones(len(A)), np.zeros(h - a + 1)])
    scale = max(cost.max(), 1e-300)
    for method in ("highs-ds", "highs-ipm", "highs"):
        res = linprog(cost / scale, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method=method)
        if res.status == 0:
            break
    if res.status != 0:
        raise RuntimeError(res.message)
    # Certify optimality on the full float matrix (HiGHS may drop entries below ~1e-9 internally).
    m = res.ineqlin.marginals  # <= 0
    rc = cost / scale - A_ub.T @ m
    gap = abs(res.fun - float(b_ub @ m)) / max(abs(res.fun), 1e-300)
    if rc.min() < -1e-9 * (cost / scale).max() or gap > 1e-9:
        raise RuntimeError(f"blocked_value LP not certified at N={N}, k={k} (reduced cost {rc.min():.1e}, gap {gap:.1e})")
    z = np.maximum(res.x, 0.0)
    y = z[:h] / cmax
    u = max(z[h], y[a - 1 :].max() if a <= h else 0.0)
    f = 1.0 / min((A @ y).min(), 1.0)  # rescale to an exact covering
    return float(f * (y[:nlow] @ g_low[:nlow] + u * T / 2))


def confident_depth(
    counts: NDArray[np.float64],
    C: float,
    sigma_C: float,
    alpha: float = float(norm.sf(3)),
    a_grid: tuple[int, ...] | None = None,
) -> ConfidentDepth:
    """Depth certified at confidence 1 - alpha (default: one-sided 3 sigma) by the sqrt-form witness.

    counts: shape (N + 1,), number of shots with Hamming weight w (may be non-integer effective
    counts); C: measured parity-oscillation amplitude, so |rho(0^N, 1^N)| = C/2, with standard
    error sigma_C. ``a_grid``: the splits a tried.
    """
    counts = np.asarray(counts, dtype=float)
    n_shots = counts.sum()
    N = len(counts) - 1
    h = N // 2
    if a_grid is None:
        a_grid = tuple(sorted({max(2, min(h, v)) for v in (3, 5, 8, 12, 16, 20, h)}))
    best = ConfidentDepth(1, alpha)
    for a in a_grid:
        al = alpha / ((2 * (a - 1) + 2) * len(a_grid))
        Pup = np.zeros(N + 1)
        for w in [*range(1, a), *range(N - a + 1, N)]:
            Pup[w] = cp_upper(counts[w], n_shots, al)
        T = cp_upper(counts[a : N - a + 1].sum(), n_shots, al)
        g_low = size_costs(Pup, "sqrt")  # only entries s < a are used
        C_lo = C - float(norm.isf(al)) * sigma_C
        for k in range(N - 1, 0, -1):
            v = blocked_value(N, k, g_low, a, T)
            if C_lo / 2 > v:
                if k + 1 > best.depth:
                    best = ConfidentDepth(k + 1, alpha, a, T, C_lo, v)
                break
    return best
