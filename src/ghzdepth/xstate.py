"""Exact k-producibility of permutation-symmetric single-coherence X states (an exponential-cone program).

A single-coherence X state is diagonal except for c = |rho(0^N, 1^N)|. When its diagonal depends only on
the Hamming weight, give it as the shell populations P_w (w = 0..N, the total population of weight w).
A shape T (``maximal_shapes``) has n_l blocks of size l. A pattern j = (j_l), 0 <= j_l <= n_l, counts the
blocks of each size that are all 1; it has weight w(j) = sum_l l j_l, multiplicity a_j = prod_l C(n_l, j_l)
and exponent vector v_j = (n_l - 2 j_l)_l. The state is k-producible iff c <= c_exact, with

    c_exact = max sum_T C_T  s.t.  F_w := sum_T C_T sum_{j: w(j) = w} a_j exp(<s_T, v_j>) <= P_w  (w = 0..N),

over weights C_T >= 0 and one tilt s_{T,l} per block size (paper, Theorem 2 and SM, symmetric reduction).
With u_T = C_T s_T each term is a perspective of exp, so this is an exponential-cone program. It is solved
in the normalised variables y_T = C_T / c, so the optimum is R = c_exact / c (k-producible iff R >= 1).

Every value reported is certified without trusting the solver:
  inner: the solver point (y, s) is re-evaluated shell by shell in 50-digit arithmetic and rescaled into
         feasibility, R_inner <= R (a k-producible decomposition with coherence c R_inner exists);
  outer: lambda_w >= 0 from the shell duals gives c_exact <= sum_w lambda_w P_w / m(lambda), where
         m(lambda) = min_T inf_s sum_j lambda_{w(j)} a_j e^{<s, v_j>} is bounded from below by weighted AM-GM
         (for q >= 0, sum q = 1, sum q v = 0: f >= exp(sum_j q_j (log lambda a_j - log q_j))), R_outer >= R.

Data. Averaging over qubit relabelings and over the local Z rotations of SM Lemma 2 preserves k-producibility,
P_w and c, and turns any state into a permutation-symmetric single-coherence X state, so c > c_exact(P, k)
certifies depth > k for any measured state. For confidence regions the shells are grouped: group g has
capacity Q_g and the constraint is sum_{w in g} F_w <= Q_g (singletons with Q = P: the point estimate).

Amplitude damping. For damped GHZ c^2 = P_0 P_N / (1 + gamma^N), so the end shells have relative slack below
double precision at large N. The pinned program replaces them by <s_T, n_T> = sigma = log(P_0 / P_N) / 2 for
every shape; its optimum R0 obeys min(R0, rho0) <= R and (R >= 1 => R0 >= 1 - sqrt(2 delta)), with
rho0 = sqrt(P_0 P_N) / c and delta = rho0 - 1 evaluated analytically.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import lgamma, log
from typing import Any, cast

import mpmath as mp
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp as _logsumexp
from scipy.stats import norm

from .combinatorics import maximal_shapes

Shape = tuple[int, ...]
DEFAULT_SOLVER = "HIGHS"
DROPS = (1e-9, 1e-7, 1e-5, 1e-3)  # inner: drop types with y_T < drop * sum y (unresolved tilts)
FLOORS = (1e-12, 1e-10, 1e-8, 1e-6, 1e-4)  # outer: floor the duals at floor * max mu
DELTA_RESOLVABLE = 1e-8  # damped GHZ: the unpinned program is used when delta exceeds this
_TRACE: list[tuple[float, float, int, int]] | None = None  # set to [] to record (R, bound, columns, added) per round


def _lse_list(x: NDArray[np.float64] | list[float]) -> float:
    """log sum exp(x) as a float."""
    return float(cast(Any, _logsumexp(x)))


# ------------------------------------------------------------------ shape data


def log_binom(n: int, r: int) -> float:
    """log C(n, r) for 0 <= r <= n."""
    return lgamma(n + 1) - lgamma(r + 1) - lgamma(n - r + 1)


@dataclass(frozen=True)
class ShapeData:
    """Patterns of one shape. sizes: distinct block sizes l (decreasing); mult: n_l.

    w: shape (J,), weight of each pattern; loga: shape (J,), log a_j; V: shape (J, L), V[j, l] = n_l - 2 j_l.
    """

    sizes: tuple[int, ...]
    mult: tuple[int, ...]
    w: NDArray[np.int64]
    loga: NDArray[np.float64]
    V: NDArray[np.float64]


@cache
def shape_data(t: Shape) -> ShapeData:
    """Enumerate the patterns j (number of all-1 blocks of each size) of shape t."""
    sizes = tuple(sorted(set(t), reverse=True))
    mult = tuple(t.count(s) for s in sizes)
    J = list(itertools.product(*[range(m + 1) for m in mult]))
    jj = np.array(J, dtype=np.int64).reshape(len(J), len(sizes))
    w = jj @ np.array(sizes, dtype=np.int64)
    loga = np.array([sum(log_binom(m, j) for m, j in zip(mult, row, strict=True)) for row in J])
    V = np.array(mult, dtype=np.float64)[None, :] - 2.0 * jj
    return ShapeData(sizes, mult, w, loga, V)


def n_cones(N: int, k: int) -> int:
    """Number of exponential cones (shape, pattern) of the program: sum_T prod_l (n_l + 1)."""
    return sum(int(np.prod([m + 1 for m in shape_data(t).mult])) for t in maximal_shapes(N, k))


# ------------------------------------------------------------------ solutions


@dataclass(frozen=True)
class XStateSolution:
    """Solver point of the (grouped) program, normalised by c: y_T = C_T / c, tilts s_T per block size.

    logQ: shape (G,), log capacity of each group; group: shape (N + 1,), group index of shell w (identity for
    the shell program, where logQ = log P); logc: log c. mu: shape (G,), duals of the group constraints; mu_alt:
    further dual candidates (the outer certificate keeps the best).
    pinned: end shells replaced by <s_T, n_T> = sigma (shell program only). R: solver optimum (not certified).
    """

    N: int
    k: int
    logQ: NDArray[np.float64]
    group: NDArray[np.int64]
    logc: float
    pinned: bool
    R: float
    y: dict[Shape, float]
    s: dict[Shape, NDArray[np.float64]]
    mu: NDArray[np.float64]
    status: str
    mu_alt: tuple[NDArray[np.float64], ...] = ()


@dataclass(frozen=True)
class XStateBounds:
    """Certified bracket R_inner <= c_exact / c <= R_outer, and the solver value R (inside it to solver accuracy)."""

    N: int
    k: int
    R: float
    R_inner: float
    R_outer: float


def _default_cap(solver: str) -> float | None:
    """sum y <= 1.5 for MOSEK (better conditioned when only R >= 1 matters); none for CLARABEL (it stalls with one)."""
    return 1.5 if solver == "MOSEK" else None


def _solve(prob: Any, solver: str, threads: int | None) -> str:
    """Solve a cvxpy problem with the requested solver only; raise if it fails or reports no (inaccurate) optimum."""
    from cvxpy.error import SolverError

    kw: dict = {}
    if solver == "MOSEK" and threads is not None:
        kw["mosek_params"] = {"MSK_IPAR_NUM_THREADS": threads}
    try:
        prob.solve(solver=solver, **kw)
    except SolverError as e:
        raise RuntimeError(f"{solver} failed: {e}") from e
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"{solver} returned status {prob.status}")
    return f"{solver}:{prob.status}"


def _sigma(logP: NDArray[np.float64], N: int) -> float:
    """sigma = log(P_0 / P_N) / 2, the balanced end tilt of the pinned program."""
    return float(0.5 * (logP[0] - logP[N]))


def _centre(
    beta: NDArray[np.float64], V: NDArray[np.float64], nt: NDArray[np.float64] | None, sigma: float
) -> tuple[NDArray[np.float64], float]:
    """(s0, t) = argmin, min over s of max_j (beta_j + <s, V_j>) (|s| <= 60; on <nt, s> = sigma if nt is given)."""
    L = V.shape[1]
    A = np.column_stack([V, -np.ones(len(V))])
    eq = {} if nt is None else {"A_eq": np.append(nt, 0.0)[None, :], "b_eq": [sigma]}
    res = linprog(
        np.append(np.zeros(L), 1.0), A_ub=A, b_ub=-beta, bounds=[(-60, 60)] * L + [(None, None)], method="highs", **eq
    )
    if res.status != 0:
        return np.zeros(L), float(np.max(beta)) if nt is None else np.inf
    return np.asarray(res.x[:L], float), float(res.x[L])


@dataclass
class _ShapeTerms:
    """Cone data of one shape: group of each pattern, constants beta' = beta + <s0, v> at the centre s0, patterns V."""

    t: Shape
    g: NDArray[np.int64]
    beta: NDArray[np.float64]
    V: NDArray[np.float64]
    s0: NDArray[np.float64]
    nt: NDArray[np.float64]


def _prepare(
    logQ: NDArray[np.float64], group: NDArray[np.int64], logc: float, N: int, k: int, pinned: bool
) -> list[_ShapeTerms]:
    """Cone data of the shapes kept in the solve.

    Each shape's tilt is centred at s0_T = argmin_s max_j (beta_j + <s, v_j>) (a small LP), so its constants
    beta'_j = beta_j + <s0_T, v_j> are <= t_T. Since y_T e^{beta_j + <s, v_j>} <= 1 for every cone, y_T <= e^{-t_T};
    shapes with t_T > min t + 30 (y_T < 1e-13 of the best shape) and shapes using a group of capacity 0 are left
    out of the solve. This only weakens the solver point: both certificates use every maximal shape.
    """
    sigma = _sigma(logQ, N) if pinned else 0.0
    data: list[tuple[float, _ShapeTerms]] = []
    for t in maximal_shapes(N, k):
        td = shape_data(t)
        sel = (td.w != 0) & (td.w != N) if pinned else np.ones(len(td.w), bool)
        g = group[td.w[sel]]
        beta = td.loga[sel] + logc - logQ[g]
        nt = np.array(td.mult, float)
        if len(beta) == 0 or not np.all(np.isfinite(beta)):
            continue
        s0, tT = _centre(beta, td.V[sel], nt if pinned else None, sigma)
        if np.isfinite(tT):
            data.append((tT, _ShapeTerms(t, g, beta + td.V[sel] @ s0, td.V[sel], s0, nt)))
    if not data:
        raise RuntimeError(f"no usable shape at N={N}, k={k}")
    tmin = min(d[0] for d in data)
    return [d[1] for d in data if d[0] <= tmin + 30.0]


def solve_xstate(
    logQ: NDArray[np.float64],
    group: NDArray[np.int64],
    logc: float,
    N: int,
    k: int,
    pinned: bool = False,
    cap: float | None = None,
    solver: str = DEFAULT_SOLVER,
    threads: int | None = None,
) -> XStateSolution:
    """max sum_T y_T s.t. sum_{w in g} F_w(y, s) / Q_g <= 1 for every group g (F in units of c).

    logQ: shape (G,), log Q_g (-inf allowed: forces y_T = 0 on shapes with strings there); group: shape (N + 1,),
    group index of each shell. For the shell program pass logQ = log P and group = arange(N + 1).
    pinned (singleton groups only): drop the end shells w = 0, N and impose <s_T, n_T> = sigma on every shape.
    solver: "HIGHS" (default; column generation, see ``_solve_cg``; open source, ships with SciPy), or any cvxpy
    exponential-cone solver ("CLARABEL", "MOSEK", ...). cap (cvxpy solvers only): optional sum y <= cap; threads:
    MOSEK thread count.
    The returned optimum is not certified: use ``certified_inner`` and ``certified_outer``.
    """
    logQ = np.asarray(logQ, dtype=float)
    group = np.asarray(group, dtype=np.int64)
    if group.shape != (N + 1,):
        raise ValueError("group must have shape (N + 1,)")
    if pinned and not np.array_equal(group, np.arange(N + 1)):
        raise ValueError("pinned=True needs singleton groups (the shell program)")
    terms = _prepare(logQ, group, logc, N, k, pinned)
    if solver == "HIGHS":
        R, ys, ss, mu, status, alt = _solve_cg(terms, len(logQ), _sigma(logQ, N) if pinned else None)
    else:
        alt = []
        R, ys, ss, mu, status = _solve_conic(
            terms, len(logQ), _sigma(logQ, N) if pinned else None, cap, solver, threads
        )
    y = {t: 0.0 for t in maximal_shapes(N, k)}
    s = {t: np.zeros(len(shape_data(t).sizes)) for t in y}
    for T, yT, sT in zip(terms, ys, ss, strict=True):
        y[T.t], s[T.t] = yT, sT
    return XStateSolution(N, k, logQ, group, float(logc), pinned, R, y, s, mu, status, tuple(alt))


def _solve_conic(
    terms: list[_ShapeTerms], n_groups: int, sigma: float | None, cap: float | None, solver: str, threads: int | None
) -> tuple[float, list[float], list[NDArray[np.float64]], NDArray[np.float64], str]:
    """The exponential-cone program through cvxpy: E >= y exp((<u, v> + beta' y) / y), u = y (s - s0)."""
    import cvxpy as cp
    from cvxpy.constraints.exponential import ExpCone

    rows_t, rows_g, rows_beta, Vblocks, uoff = [], [], [], [], [0]
    for i, T in enumerate(terms):
        rows_t.append(np.full(len(T.g), i))
        rows_g.append(T.g)
        rows_beta.append(T.beta)
        Vblocks.append(T.V)
        uoff.append(uoff[-1] + T.V.shape[1])
    ti = np.concatenate(rows_t)
    gi = np.concatenate(rows_g)
    beta = np.concatenate(rows_beta)
    Au = sp.block_diag([sp.csr_matrix(V) for V in Vblocks], format="csr")
    Sy = sp.csr_matrix((np.ones(len(ti)), (np.arange(len(ti)), ti)), shape=(len(ti), len(terms)))
    ys = cp.Variable(len(terms), nonneg=True)
    u = cp.Variable(uoff[-1])
    E = cp.Variable(len(ti), nonneg=True)
    cons: list[Any] = [ExpCone(Au @ u + cp.multiply(beta, Sy @ ys), Sy @ ys, E)]
    groups = np.unique(gi)
    G = sp.csr_matrix(
        (np.ones(len(gi)), (np.searchsorted(groups, gi), np.arange(len(gi)))), shape=(len(groups), len(gi))
    )
    gcon = cast(Any, G @ E <= 1.0)
    cons.append(gcon)
    if sigma is not None:  # <n_T, s> = sigma  <=>  <n_T, u> = (sigma - <n_T, s0>) y
        Nmat = sp.lil_matrix((len(terms), uoff[-1]))
        rhs = np.zeros(len(terms))
        for i, T in enumerate(terms):
            Nmat[i, uoff[i] : uoff[i + 1]] = T.nt
            rhs[i] = sigma - T.nt @ T.s0
        cons.append(sp.csr_matrix(Nmat) @ u == cp.multiply(rhs, ys))
    if cap is not None:
        cons.append(cp.sum(ys) <= cap)
    prob = cp.Problem(cp.Maximize(cp.sum(ys)), cons)
    status = _solve(prob, solver, threads)
    if ys.value is None or u.value is None:
        raise RuntimeError(f"no solution returned: {status}")
    yv = np.maximum(np.asarray(ys.value, dtype=float), 0.0)
    uv = np.asarray(u.value, dtype=float)
    ss = [T.s0 + (uv[uoff[i] : uoff[i + 1]] / yv[i] if yv[i] > 0 else 0.0) for i, T in enumerate(terms)]
    mu = np.zeros(n_groups)
    mu[groups] = np.maximum(np.asarray(gcon.dual_value, dtype=float).ravel(), 0.0)
    return float(cast(Any, prob.value)), [float(v) for v in yv], ss, mu, status


def _lse(a: NDArray[np.float64]) -> float:
    """log sum exp(a), fast path for finite 1-D input."""
    m = float(a.max())
    return m + float(np.log(np.exp(a - m).sum()))


def _min_lse(
    alpha: NDArray[np.float64], W: NDArray[np.float64], z0: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float]:
    """(z, value) approximately minimising log sum_j exp(alpha_j + <W_j, z>) from z0 (Levenberg-Marquardt, |z| <= 80).

    Only the value matters to callers that certify (they re-derive a bound from the point); the minimiser need not
    be exact.
    """
    z = z0.copy()
    a = alpha + W @ z
    L = _lse(a)
    lam = 1e-10
    eye = np.eye(W.shape[1])
    for _ in range(200):
        q = np.exp(a - L)
        g = W.T @ q
        if np.max(np.abs(g)) < 1e-14:
            break
        H = (W * q[:, None]).T @ W - np.outer(g, g)
        scale = max(float(np.trace(H)), float(g @ g), 1e-12)  # H ~ 0 where one pattern dominates
        while lam < 1e8:
            d = np.linalg.solve(H + lam * scale * eye, -g)
            an = alpha + W @ (z + d)
            Ln = _lse(an)
            if Ln < L + 1e-4 * float(g @ d):
                lam = max(lam / 10, 1e-12)
                break
            lam *= 10
        else:
            break
        if L - Ln < 1e-16 * max(1.0, abs(L)):
            z, L, a = z + d, Ln, an
            break
        z, L, a = z + d, Ln, an
        if np.max(np.abs(z)) > 80:
            break
    return z, L


def _master_lp(
    c: NDArray[np.float64], A: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """max c.x s.t. A x <= 1, x >= 0 by HiGHS (dual simplex first): (value, x, row duals >= 0)."""
    res = None
    for method in ("highs-ds", "highs-ipm", "highs"):
        res = linprog(-c, A_ub=A, b_ub=np.ones(A.shape[0]), bounds=(0, None), method=method)
        if res.status == 0:
            break
    if res is None or res.status != 0:
        raise RuntimeError(f"HiGHS master LP failed: {None if res is None else res.message}")
    return -float(res.fun), np.asarray(res.x), np.maximum(-np.asarray(res.ineqlin.marginals), 0.0)


def _solve_cg(
    terms: list[_ShapeTerms], n_groups: int, sigma: float | None, rtol: float = 1e-8, max_rounds: int = 300
) -> tuple[float, list[float], list[NDArray[np.float64]], NDArray[np.float64], str, list[NDArray[np.float64]]]:
    """The program by column generation: an LP over fixed tilts (HiGHS) plus Newton pricing of new tilts.

    For fixed tilts the program is an LP in the weights. A column is a pair (T, s) with entries
    a_g = sum_{j in g} e^{beta_j + <s, v_j>}; the master LP max sum x s.t. A x <= 1 has value R. A dual mu >= 0
    with A^T mu >= 1 prices the tilts of shape T by f_T(s) = sum_j mu_{g(j)} e^{beta_j + <s, v_j>} (convex in s),
    and sum mu / min_T inf_s f_T bounds the program's optimum (weak duality). Each round prices at the master's
    duals and adds the minimisers with f_T < 1, until the best bound is within rtol of R, no column is added, or R
    stalls for 15 rounds. Columns of one shape are then merged in (y, u = y s): by convexity of the perspective the
    merged point uses no more of any group. The dual candidates returned for the witness are the master's final
    duals, those of the best bound and the stationary dual (``_stationary_dual``). The bound used for stopping comes
    from numerical minima, so it is not a certificate. Pinned: tilts on <n_T, s> = sigma (s = s_c + B z).
    """
    frames = []
    for T in terms:
        if sigma is not None:
            sc = (sigma - T.nt @ T.s0) * T.nt / (T.nt @ T.nt)
            B = np.linalg.qr(np.column_stack([T.nt, np.eye(len(T.nt))]))[0][:, 1 : len(T.nt)]
        else:
            sc, B = np.zeros(len(T.nt)), np.eye(len(T.nt))
        frames.append((sc, B, T.beta + T.V @ sc, T.V @ B))  # s = s0 + sc + B z

    def column(i: int, z: NDArray[np.float64]) -> NDArray[np.float64]:
        T, (_, _, b, W) = terms[i], frames[i]
        c = np.zeros(n_groups)
        np.add.at(c, T.g, np.exp(np.minimum(b + W @ z, 700.0)))
        return c

    zs = [np.zeros(f[1].shape[1]) for f in frames]
    cols = [column(i, zs[i]) for i in range(len(terms))]
    owner = list(range(len(terms)))
    colz = [z.copy() for z in zs]
    for i, T in enumerate(terms):  # also start from the tilt closest to zero (optimal for pair-symmetric data)
        z = -frames[i][1].T @ (T.s0 + frames[i][0])
        cols.append(column(i, z))
        owner.append(i)
        colz.append(z)

    def merged(x: NDArray[np.float64]) -> tuple[list[float], list[NDArray[np.float64]]]:
        ys = [0.0] * len(terms)
        us = [np.zeros(f[1].shape[1]) for f in frames]
        for xi, i, z in zip(x, owner, colz, strict=False):
            if xi > 0:
                ys[i] += float(xi)
                us[i] = us[i] + xi * z
        return ys, [us[i] / ys[i] if ys[i] > 0 else zs[i] for i in range(len(terms))]

    best_bound, best_mu, best_R, stall, status = np.inf, np.zeros(n_groups), 0.0, 0, "HIGHS:max_rounds"
    R, x, mu = 0.0, np.zeros(len(cols)), np.zeros(n_groups)
    for _ in range(max_rounds):
        A = np.array(cols).T
        cmax = A.max(axis=0)
        R, x, mu = _master_lp(1.0 / cmax, A / cmax)  # x' = x cmax: entries in [0, 1]
        x = x / cmax
        lmp = np.log(np.maximum(mu, 1e-12 * max(float(mu.max()), 1e-300)))  # floored: pricing stays coercive
        worst, added = np.inf, 0
        for i, T in enumerate(terms):
            W = frames[i][3]
            alpha = lmp[T.g] + frames[i][2]
            if W.shape[1]:  # from the last tilt; if that finds no improving tilt, also from the centre
                z, val = _min_lse(alpha, W, zs[i])
                if val >= -1e-12:
                    z, val = min((z, val), _min_lse(alpha, W, np.zeros(W.shape[1])), key=lambda r: r[1])
            else:
                z, val = zs[i], _lse(alpha)
            worst = min(worst, val)
            if val < -1e-12:
                zs[i] = z
                cols.append(column(i, z))
                owner.append(i)
                colz.append(z.copy())
                added += 1
        bound = float(np.exp(lmp).sum() * np.exp(-worst))  # weak duality: optimum <= sum mu / m(mu)
        if bound < best_bound:
            best_bound, best_mu = bound, np.exp(lmp)
        if _TRACE is not None:
            _TRACE.append((R, best_bound, len(cols), added))
        if best_bound <= R * (1 + rtol):
            status = "HIGHS:optimal"
            break
        if added == 0:
            status = "HIGHS:no_improving_column"
            break
        stall = 0 if R > best_R * (1 + 1e-12) else stall + 1
        best_R = max(best_R, R)
        if stall >= 15:
            status = "HIGHS:stalled"
            break
    ys, zm = merged(x)
    ss = [T.s0 + frames[i][0] + frames[i][1] @ zm[i] for i, T in enumerate(terms)]
    alt = [best_mu] if np.isfinite(best_bound) else []
    mu_s = _stationary_dual(np.array(cols[: len(x)]).T, mu, ys, zm, terms, frames, n_groups)
    if mu_s.sum() <= R * (1 + 1e-6):
        alt.append(mu_s)
    return R, ys, ss, mu, status, alt


def _stationary_dual(
    A: NDArray[np.float64],
    mu: NDArray[np.float64],
    ys: list[float],
    zm: list[NDArray[np.float64]],
    terms: list[_ShapeTerms],
    frames: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]],
    n_groups: int,
) -> NDArray[np.float64]:
    """Cheapest dual pricing every column at >= 1 for which the active shapes' merged tilts are stationary.

    The master's vertex duals are often degenerate (e.g. rows w and N - w with equal entries), and a vertex dual
    lets tilts lower f_T below 1, which weakens both pricing and the witness. Requiring grad_z f_T(z_T; mu) ~ 0
    (relative 1e-9 .. 1e-5) at every active shape picks the right dual on that face. Falls back to mu.
    A: shape (G, columns), the unscaled master matrix.
    """
    tot = sum(ys)
    G_rows, G_scale = [], []
    for i, T in enumerate(terms):
        if ys[i] <= 1e-9 * tot or frames[i][3].shape[1] == 0:
            continue
        _, _, b, W = frames[i]
        e = np.exp(np.minimum(b + W @ zm[i], 700.0))
        for d in range(W.shape[1]):
            row = np.zeros(n_groups)
            np.add.at(row, T.g, e * W[:, d])
            G_rows.append(row)
            G_scale.append(float(np.abs(e * W[:, d]).sum()))
    if not G_rows:
        return mu
    cmax = A.max(axis=0)
    G, gs = np.array(G_rows), np.array(G_scale) * max(float(mu.max()), 1e-300)
    for eps in (1e-9, 1e-7, 1e-5):
        res = linprog(
            np.ones(n_groups),
            A_ub=np.vstack([-(A / cmax).T, G, -G]),
            b_ub=np.concatenate([-1.0 / cmax, eps * gs, eps * gs]),
            bounds=(0, None),
            method="highs",
        )
        if res.status == 0:
            return np.maximum(np.asarray(res.x), 0.0)
    return mu


def solve_shells(
    logP: NDArray[np.float64],
    logc: float,
    N: int,
    k: int,
    pinned: bool = False,
    cap: float | None = None,
    solver: str = DEFAULT_SOLVER,
    threads: int | None = None,
) -> XStateSolution:
    """The shell program (one constraint per weight w = 0..N): ``solve_xstate`` with singleton groups.

    logP: shape (N + 1,), log P_w; logc: log c. Optimum R = c_exact / c (or R0 if pinned).
    """
    return solve_xstate(logP, np.arange(N + 1), logc, N, k, pinned, cap, solver, threads)


# ------------------------------------------------------------------ inner certificate


def _shell_log_usage(
    sol: XStateSolution, y: dict[Shape, float], s: dict[Shape, NDArray[np.float64]]
) -> NDArray[np.float64]:
    """log F_w(y, s) per shell w = 0..N in units of 1 (not of the capacity), summed in 50-digit arithmetic."""
    N = sol.N
    terms: list[list[float]] = [[] for _ in range(N + 1)]
    for t, yt in y.items():
        if yt <= 0:
            continue
        td = shape_data(t)
        lt = np.log(yt) + td.loga + td.V @ s[t] + sol.logc
        for w, v in zip(td.w, lt, strict=True):
            terms[int(w)].append(float(v))
    out = np.full(N + 1, -np.inf)
    with mp.workdps(50):
        for w in range(N + 1):
            if terms[w]:
                out[w] = float(mp.log(mp.fsum(mp.exp(mp.mpf(v)) for v in terms[w])))
    return out


def certified_inner(sol: XStateSolution) -> float:
    """Largest R_inner such that a cleaned, rescaled copy of the solver point satisfies every group constraint.

    Cleaning: shapes with y_T < drop * sum y are removed (best of ``DROPS``); if pinned, each tilt is projected
    exactly onto <s, n_T> = sigma and the end shells are left out (their usage is then sum(y) / rho0, which the
    caller must check: ``damped_ghz_verdict`` does). Then y is rescaled by min(1, 1 / max usage).
    R_inner >= 1 certifies that the permutation-symmetric single-coherence X state with these data (for the
    grouped program: some state with data in the region) is k-producible.
    """
    N, tot, best = sol.N, sum(sol.y.values()), 0.0
    s = dict(sol.s)
    if sol.pinned:
        sigma = _sigma(sol.logQ, N)
        for t in s:
            nt = np.array(shape_data(t).mult, float)
            s[t] = s[t] + (sigma - nt @ s[t]) / (nt @ nt) * nt
    for drop in DROPS:
        y = {t: v for t, v in sol.y.items() if v >= drop * tot}
        lu = _shell_log_usage(sol, y, s)
        if sol.pinned:
            lu[0] = lu[N] = -np.inf
        worst = -np.inf
        for g in np.unique(sol.group):
            ws = np.nonzero(sol.group == g)[0]
            vals = lu[ws][np.isfinite(lu[ws])]
            if len(vals) == 0:
                continue
            if not np.isfinite(sol.logQ[g]):
                worst = np.inf
                break
            with mp.workdps(50):
                lg = float(mp.log(mp.fsum(mp.exp(mp.mpf(float(v))) for v in vals)))
            worst = max(worst, lg - float(sol.logQ[g]))
        scale = 0.0 if worst == np.inf else min(1.0, float(np.exp(-worst)))
        best = max(best, scale * sum(y.values()))
    return best


# ------------------------------------------------------------------ outer certificate


def covering_lower_bound(
    loglam: NDArray[np.float64], t: Shape, sigma: float | None = None, N: int | None = None
) -> tuple[float, float]:
    """(rigorous lower bound, numerical value) of log inf_s f_T(s), f_T(s) = sum_j lambda_{w(j)} a_j e^{<s, v_j>}.

    loglam: shape (N + 1,), log lambda_w (-inf allowed). sigma given: the infimum is over the hyperplane
    <s, n_T> = sigma and the end strings w = 0, N are excluded (pinned program). The bound is weighted AM-GM
    with weights q (softmax at the numerical minimiser), made exactly rational with sum q v = 0 (pinned:
    sum q v parallel to n_T) by ``_exact_balanced_weights``, so the bound holds for every tilt s. If no such
    weights are found the bound is -inf (nothing certified), never an unproved number.
    """
    td = shape_data(t)
    alpha = loglam[td.w] + td.loga
    V = td.V
    Vint = td.V.astype(np.int64)  # exact integer patterns, for the exact AM-GM weights
    keep = np.isfinite(alpha)
    if sigma is not None:
        assert N is not None
        keep &= (td.w != 0) & (td.w != N)
        nt = np.array(td.mult, float)
        sc = sigma * nt / (nt @ nt)
        Q = np.linalg.qr(np.column_stack([nt, np.eye(len(nt))]))[0]
        B = Q[:, 1 : len(nt)]
        alpha = alpha + V @ sc
        V = V @ B
        m = np.array(td.mult, dtype=np.int64)  # integer basis of the complement of n_T: m_0 e_i - m_i e_0
        Bint = np.zeros((len(m), len(m) - 1), dtype=np.int64)
        for i in range(1, len(m)):
            Bint[0, i - 1], Bint[i, i - 1] = -m[i], m[0]
        Vint = Vint @ Bint
    alpha, V, Vint = alpha[keep], V[keep], Vint[keep]
    if len(alpha) == 0:
        return -np.inf, -np.inf
    if V.shape[1] == 0:
        val = float(_lse(alpha))
        return val, val

    def F(z: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        zz = alpha + V @ z
        L = _lse(zz)
        return L, V.T @ np.exp(zz - L)

    z = minimize(F, np.zeros(V.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-12, "maxiter": 10000}).x
    for _ in range(30):  # Newton polish of the stationarity condition
        zz = alpha + V @ z
        q = np.exp(zz - _lse(zz))
        g = V.T @ q
        if np.max(np.abs(g)) < 1e-15:
            break
        H = (V * q[:, None]).T @ V - np.outer(g, g)
        z = z - np.linalg.lstsq(H, g, rcond=None)[0]
    zz = alpha + V @ z
    val = _lse_list(zz)
    q = np.exp(zz - val)
    g = V.T @ q
    M = (V * q[:, None]).T @ V
    q2 = np.maximum(q - q * (V @ np.linalg.lstsq(M, g, rcond=None)[0]), 0.0)
    q2 = q2 / q2.sum()
    qx = _exact_balanced_weights(q2, Vint)
    if qx is None:
        return -np.inf, val
    # Weighted AM-GM with exact rational weights (sum q = 1, sum_j q_j v_j = 0 exactly, so the bound holds for
    # every s): f_T(s) >= exp(sum_j q_j (alpha_j - log q_j)). Evaluated in 50 digits, rounded down by a margin.
    with mp.workdps(50):
        b = mp.fsum(mp.mpf(int(qj.p)) / int(qj.q) * (mp.mpf(float(alpha[j])) - mp.log(mp.mpf(int(qj.p)) / int(qj.q)))
                    for j, qj in qx.items())
        bound = float(b - (abs(b) + 1) * mp.mpf(10) ** -12)
    return bound, val


def _exact_balanced_weights(q: NDArray[np.float64], W: NDArray[np.int64]) -> dict[int, Any] | None:
    """Exact rational q' >= 0 with sum q' = 1 and W^T q' = 0, close to the float weights q; None if none found.

    q: shape (J,), float weights; W: shape (J, d), integer patterns. q is rounded to integers (x 2^60) on its
    support, then corrected by q' = q - q o (W a) with (W^T diag(q) W) a = W^T q, solved exactly over Q
    (python-flint) on a set of linearly independent columns of W.
    """
    import flint

    sup = np.nonzero(q > 0)[0]
    qi = [int(round(v * 2.0**60)) for v in q[sup]]
    keep = [i for i, v in enumerate(qi) if v > 0]
    sup, qi = sup[keep], [qi[i] for i in keep]
    if len(sup) == 0:
        return None
    Ws = [[int(x) for x in W[j]] for j in sup]
    d = W.shape[1]
    cols: list[int] = []  # independent columns (W^T q' = 0 on them implies it on all)
    for c in range(d):
        trial = cols + [c]
        if flint.fmpz_mat([[row[i] for i in trial] for row in Ws]).rank() == len(trial):
            cols = trial
    q_exact: list[Any]
    if cols:
        Wc = [[row[i] for i in cols] for row in Ws]
        r = len(cols)
        M = [[sum(qv * row[a] * row[b] for qv, row in zip(qi, Wc, strict=True)) for b in range(r)] for a in range(r)]
        gv = [[sum(qv * row[a] for qv, row in zip(qi, Wc, strict=True))] for a in range(r)]
        a = flint.fmpq_mat(M).solve(flint.fmpq_mat(gv))
        q_exact = [flint.fmpq(qv) * (1 - sum((flint.fmpq(row[i]) * a[i, 0] for i in range(r)), flint.fmpq(0)))
                   for qv, row in zip(qi, Wc, strict=True)]
        if any(v < 0 for v in q_exact):
            return None
        for i in range(d):  # exact check of the balance on every column
            if sum((v * row[i] for v, row in zip(q_exact, Ws, strict=True)), flint.fmpq(0)) != 0:
                return None
    else:
        q_exact = [flint.fmpq(qv) for qv in qi]
    tot = sum(q_exact, flint.fmpq(0))
    if tot <= 0:
        return None
    return {int(j): v / tot for j, v in zip(sup, q_exact, strict=True) if v > 0}


def witness_constant(loglam: NDArray[np.float64], N: int, k: int, sigma: float | None = None) -> float:
    """Rigorous lower bound on log m_k(lambda) = log min_T inf_s f_T(s) over the maximal shapes."""
    return min(covering_lower_bound(loglam, t, sigma, N)[0] for t in maximal_shapes(N, k))


def certified_outer(sol: XStateSolution) -> tuple[float, NDArray[np.float64]]:
    """(R_outer, log lambda): c_exact <= c R_outer for every state with data in the groups' region.

    lambda_w = mu_g / Q_g for w in g, from the solver duals floored at ``FLOORS`` (best kept); groups with
    Q_g = 0 cost nothing, so their lambda is set large. lambda is returned normalised so that m_k(lambda) >= 1.
    The bound holds whatever lambda is (weak duality), so choosing it from the same data introduces no bias.
    Pinned: bounds R0 (tilts on the hyperplane, end shells excluded). R_outer = inf if nothing is certified.
    """
    N = sol.N
    zero = ~np.isfinite(sol.logQ)
    sigma = _sigma(sol.logQ, N) if sol.pinned else None
    best_R, best_ll = np.inf, np.full(N + 1, -np.inf)
    cands = [sol.mu, *sol.mu_alt]
    singletons = np.array_equal(sol.group, np.arange(N + 1))
    if singletons and np.allclose(sol.logQ, sol.logQ[::-1], rtol=0, atol=1e-12, equal_nan=True):
        # Reflection w <-> N - w (with s -> -s) maps the program to itself, so it keeps m(mu); m is concave, so
        # the symmetrised dual is at least as good.
        cands += [(m + m[::-1]) / 2 for m in cands]
    for mu0, floor in itertools.product(cands, FLOORS):
        mu = np.maximum(mu0, floor * max(float(mu0.max()), 1e-300))
        mu[zero] = 0.0
        if sol.pinned:
            mu[0] = mu[N] = 0.0
        with np.errstate(divide="ignore"):
            llg = np.where(zero | (mu <= 0), -np.inf, np.log(np.where(mu > 0, mu, 1.0)) - np.where(zero, 0.0, sol.logQ))
        for off in (5.0, 15.0, 40.0) if zero.any() else (None,):
            ll = llg.copy()
            if off is not None:
                ll[zero] = float(np.max(llg[~zero])) + off
            loglam = ll[sol.group]
            lm = witness_constant(loglam, N, sol.k, sigma)
            if not np.isfinite(lm):
                continue
            R = float(np.exp(np.log(mu.sum()) - lm - sol.logc))
            if R < best_R:
                best_R, best_ll = R, loglam - lm
    return best_R, best_ll


def certified_bounds(sol: XStateSolution) -> XStateBounds:
    """Both certificates of a solution; raises if they are inconsistent (R_inner > R_outer beyond rounding)."""
    rin = certified_inner(sol)
    rout = certified_outer(sol)[0]
    if rin > rout * (1 + 1e-9):
        raise RuntimeError(f"inconsistent certificates at N={sol.N}, k={sol.k}: inner {rin} > outer {rout}")
    return XStateBounds(sol.N, sol.k, sol.R, rin, rout)


def xstate_bounds(
    P: NDArray[np.float64], c: float, k: int, solver: str = DEFAULT_SOLVER, threads: int | None = None
) -> XStateBounds:
    """Certified bracket on c_exact / c for the permutation-symmetric single-coherence X state (P_w, c).

    P: shape (N + 1,), shell populations P_w (total population of Hamming weight w); c = |rho(0^N, 1^N)| > 0.
    R_inner >= 1: k-producible; R_outer < 1: depth > k (for any state with these P_w and c).
    """
    P = np.asarray(P, dtype=float)
    N = len(P) - 1
    with np.errstate(divide="ignore"):
        sol = solve_shells(np.log(P), float(np.log(c)), N, k, solver=solver, threads=threads)
    return certified_bounds(sol)


# ------------------------------------------------------------------ closed forms and the zero-tilt LP


def k1_closed_form(logP: NDArray[np.float64], logc: float, N: int) -> float:
    """k = 1: R = max_s min_w d_w e^{-s(N - 2w)} / c, d_w = P_w / C(N, w) (one shape, one tilt), by an LP in (log R, s).

    This is the single-coherence case of the separability criterion of Ha, Han and Kye (Thm 4.4).
    """
    w = np.arange(N + 1)
    logd = np.asarray(logP, float) - np.array([log_binom(N, x) for x in range(N + 1)])
    fin = np.isfinite(logd)
    A = np.column_stack([np.ones(fin.sum()), (N - 2 * w[fin]).astype(float)])
    res = linprog([-1.0, 0.0], A_ub=A, b_ub=logd[fin], bounds=[(None, None), (None, None)], method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(np.exp(-res.fun - logc))


# ------------------------------------------------------------------ amplitude-damped GHZ


def damped_ghz_shells(N: int, gamma: float, t2_over_t1: float = 2.0) -> tuple[NDArray[np.float64], float]:
    """GHZ_N under identical amplitude damping gamma (1 = excited decays to 0), plus pure dephasing: (log P_w, log c).

    P_w = C(N, w) (1-gamma)^w gamma^(N-w) / 2 + [w = 0] / 2. Coherence c = (1-gamma)^(N/r) / 2 with r = T2/T1 in (0, 2];
    r = 2 is pure amplitude damping.
    """
    if not 0 < gamma < 1:
        raise ValueError("need 0 < gamma < 1")
    if not 0 < t2_over_t1 <= 2:
        raise ValueError("need 0 < T2/T1 <= 2")
    w = np.arange(N + 1)
    lb = np.array([log_binom(N, x) for x in range(N + 1)])
    logP = lb + w * np.log1p(-gamma) + (N - w) * np.log(gamma) - log(2)
    logP[0] = np.log1p(gamma**N) - log(2)
    logc = (N / t2_over_t1) * np.log1p(-gamma) - log(2)
    return logP, float(logc)


def _damped_log_rho0(N: int, gamma: float, r: float) -> float:
    """log rho0 = log sqrt(P_0 P_N) / c for damped GHZ, analytic (no cancellation); >= 0 for r <= 2."""
    return 0.5 * float(np.log1p(gamma**N)) + N * (0.5 - 1.0 / r) * float(np.log1p(-gamma))


@dataclass(frozen=True)
class DampedVerdict:
    """Certified verdict for damped GHZ at one gamma: kprod (R_inner >= 1) or entangled (R_outer < 1 - window).

    pinned: whether the pinned program was used; window = sqrt(2 delta) (0 if unpinned).
    """

    N: int
    k: int
    gamma: float
    kprod: bool
    pinned: bool
    R: float
    R_inner: float
    R_outer: float
    window: float


def damped_ghz_verdict(
    N: int, k: int, gamma: float, t2_over_t1: float = 2.0, solver: str = DEFAULT_SOLVER, threads: int | None = None
) -> DampedVerdict:
    """Is GHZ_N under amplitude damping gamma k-producible? Certified both ways; raises if neither certificate holds.

    Uses the unpinned shell program when delta = rho0 - 1 > 1e-8, else the pinned program (window sqrt(2 delta)).
    """
    logP, logc = damped_ghz_shells(N, gamma, t2_over_t1)
    lr0 = _damped_log_rho0(N, gamma, t2_over_t1)
    delta = float(np.expm1(lr0))
    pinned = delta <= DELTA_RESOLVABLE
    sol = solve_shells(logP, logc, N, k, pinned=pinned, cap=_default_cap(solver), solver=solver, threads=threads)
    b = certified_bounds(sol)
    window = float(np.sqrt(2 * delta)) if pinned else 0.0
    if b.R_inner >= 1.0:  # pinned: also needs rho0 >= 1, true for r <= 2
        kprod = True
    elif b.R_outer < 1.0 - window:
        kprod = False
    else:
        raise RuntimeError(
            f"undecided at N={N}, k={k}, gamma={gamma}: R_inner={b.R_inner}, R_outer={b.R_outer}, window={window}"
        )
    return DampedVerdict(N, k, gamma, kprod, pinned, b.R, b.R_inner, b.R_outer, window)


@dataclass(frozen=True)
class DampingThreshold:
    """gamma*_k(N) in [lo, hi]: depth > k certified at lo, k-producible certified at hi; steps: every verdict."""

    N: int
    k: int
    lo: float
    hi: float
    steps: list[DampedVerdict]


def damping_threshold(
    N: int,
    k: int,
    bracket: tuple[float, float] | None = None,
    tol: float = 1e-4,
    t2_over_t1: float = 2.0,
    solver: str = DEFAULT_SOLVER,
    threads: int | None = None,
) -> DampingThreshold:
    """Exact threshold gamma*_k(N) of amplitude-damped GHZ_N (k-producible above it), by certified bisection.

    The state is assumed to become more k-producible with gamma (checked on the visited points: a kprod verdict
    below an entangled one raises). bracket: (lo, hi) with an entangled verdict at lo and a kprod one at hi; both
    are certified, so a wrong bracket raises. Default lo = the no-tilt threshold ``damping_threshold_sqrt`` (an
    outer relaxation, so the state is entangled there), hi found by halving 1 - gamma. Needs k >= 2 (for k = 1 the
    state is never separable: R = gamma^(N/2) < 1).
    """
    if k < 2:
        raise ValueError("k = 1: damped GHZ is never fully separable for gamma < 1")
    steps: list[DampedVerdict] = []

    def verdict(g: float) -> bool:
        v = damped_ghz_verdict(N, k, g, t2_over_t1, solver, threads)
        steps.append(v)
        return v.kprod

    if bracket is None:
        lo = (damping_threshold_sqrt(N, k) if t2_over_t1 == 2.0 else 1e-3) * (1 - 1e-6)
        if verdict(lo):
            raise RuntimeError(f"k-producible at the no-tilt threshold {lo}")
        lo0, hi = lo, None
        for m in range(1, 40):
            g = 1 - (1 - lo0) / 2**m
            if verdict(g):
                hi = g
                break
            lo = g
        if hi is None:
            raise RuntimeError("no k-producible gamma found below 1")
    else:
        lo, hi = bracket
        if not verdict(hi):
            raise RuntimeError(f"bracket upper end {hi} is not k-producible")
        if verdict(lo):
            raise RuntimeError(f"bracket lower end {lo} is k-producible")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if verdict(mid):
            hi = mid
        else:
            lo = mid
    kp = sorted((v.gamma, v.kprod) for v in steps)
    if any(a and not b for (_, a), (_, b) in zip(kp, kp[1:], strict=False)):
        raise RuntimeError("verdicts are not monotone in gamma")
    return DampingThreshold(N, k, lo, hi, steps)


def damping_threshold_sqrt(N: int, k: int) -> float:
    """No-tilt threshold gamma_sqrt = Y*^(-2/N) of damped GHZ (r = 2): the coverings of Theorem 1 with sqrt costs.

    For damping sqrt(P_s P_{N-s}) = C(N, s) (gamma (1-gamma))^(N/2) / 2 on every cut size, so the sqrt witness
    reads V_k / c = Y* gamma^(N/2). Y* is the exact rational optimum of ``symmetric_lp``.
    """
    from .lp import symmetric_lp

    Y = symmetric_lp(N, k, exact=True).Y
    assert isinstance(Y, Fraction)
    with mp.workdps(30):
        return float((mp.mpf(Y.numerator) / Y.denominator) ** (mp.mpf(-2) / N))


# ------------------------------------------------------------------ data: point estimate and confidence region


def point_groups(P: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Singleton groups at the point estimate: (log P_w, identity map)."""
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(P, float)), np.arange(len(P))


def region_groups(Pup: NDArray[np.float64], a: int, T: float) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Shells 0..a-1 and N-a+1..N individually (capacity Pup[w]); the middle block [a, N-a] one group (capacity T)."""
    N = len(Pup) - 1
    group = np.empty(N + 1, dtype=np.int64)
    logQ = []
    gid = 0
    for w in range(N + 1):
        if a <= w <= N - a:
            continue
        group[w] = gid
        logQ.append(np.log(Pup[w]) if Pup[w] > 0 else -np.inf)
        gid += 1
    group[a : N - a + 1] = gid
    logQ.append(np.log(T) if T > 0 else -np.inf)
    return np.array(logQ), group


@dataclass(frozen=True)
class XStateDepth:
    """Certified depth (depth >= D; 1 if nothing certified) from the exact single-coherence X-state witness on (P_w, C).

    R_outer: certified c_exact / c at k = D - 1 (< 1). R_inner_at_D: certified inner value at k = D on the same
    data (>= 1: these P_w and C are reproduced by a D-producible state, so no criterion reading only them can
    certify more; None if not computed or D = N). For a confidence region also the winning split a, the middle
    bound T_up and C_lo.
    """

    depth: int
    R_outer: float | None = None
    R_inner_at_D: float | None = None
    alpha: float | None = None
    a: int | None = None
    T_up: float | None = None
    C_lo: float | None = None


def _depth_search(
    logQ: NDArray[np.float64],
    group: NDArray[np.int64],
    logc: float,
    N: int,
    k_floor: int,
    inner: bool,
    solver: str,
    threads: int | None,
) -> XStateDepth | None:
    """Search k >= k_floor for the largest certified k (c_exact is non-decreasing in k); None if k_floor fails.

    Solver verdicts (R < 1) steer a gallop then a bisection; the final k carries a rigorous outer certificate
    (R_outer < 1), lowering k until one holds (never below k_floor).
    """
    cache: dict[int, XStateSolution] = {}

    def sol(k: int) -> XStateSolution:
        if k not in cache:
            cache[k] = solve_xstate(logQ, group, logc, N, k, cap=_default_cap(solver), solver=solver, threads=threads)
        return cache[k]

    k_floor = max(1, min(k_floor, N - 1))
    if sol(N - 1).R < 1.0:
        K = N - 1
    elif sol(k_floor).R >= 1.0:
        return None
    else:
        lo, step = k_floor, 1
        while lo + step < N - 1 and sol(lo + step).R < 1.0:
            lo, step = lo + step, 2 * step
        hi = min(lo + step, N - 1)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if sol(mid).R < 1.0:
                lo = mid
            else:
                hi = mid
        K = lo
    while K >= k_floor:
        R_out = certified_outer(sol(K))[0]
        if R_out < 1.0:
            break
        K -= 1
    else:
        return None
    D = K + 1
    rin = certified_inner(sol(D)) if inner and D <= N - 1 else None
    return XStateDepth(D, R_out, rin)


def _with_floor(search: Callable[[int], XStateDepth | None], k_floor: int) -> XStateDepth:
    """Run the search from k_floor, lowering the floor by 4 until a depth is certified or k_floor = 1."""
    while True:
        r = search(k_floor)
        if r is not None:
            return r
        if k_floor <= 1:
            return XStateDepth(1)
        k_floor = max(1, k_floor - 4)


def xstate_depth(
    P: NDArray[np.float64],
    C: float,
    k_floor: int | None = None,
    inner: bool = True,
    solver: str = DEFAULT_SOLVER,
    threads: int | None = None,
) -> XStateDepth:
    """Depth certified at the point estimate by the exact single-coherence X-state witness: c = C/2 > c_exact(P, k) => depth > k.

    P: shape (N + 1,), Hamming-weight distribution P[w] (w = number of 1s); C = 2 |rho(0^N, 1^N)|, the
    parity-oscillation amplitude. Valid for any measured state (see module docstring). k_floor: where the search
    starts (small k has many shapes and is slow); default the depth certified by the sqrt cut-covering witness,
    minus 1 (c_exact <= V_k, so it is certified there too; the search checks this and lowers the floor if not).
    inner: also certify the inner value at k = D (whether D is the most (P_w, C) can certify).
    """
    from .witness import certified_depth

    P = np.asarray(P, dtype=float)
    N = len(P) - 1
    if C <= 0:
        return XStateDepth(1)
    if k_floor is None:
        k_floor = max(1, certified_depth(P, C / 2) - 1)
    logQ, group = point_groups(P)
    logc = float(np.log(C / 2))
    return _with_floor(lambda kf: _depth_search(logQ, group, logc, N, kf, inner, solver, threads), k_floor)


def confident_xstate_depth(
    counts: NDArray[np.float64],
    C: float,
    sigma_C: float,
    alpha: float = float(norm.sf(3)),
    a_grid: tuple[int, ...] | None = None,
    k_floor: int | None = None,
    solver: str = DEFAULT_SOLVER,
    threads: int | None = None,
) -> XStateDepth:
    """Depth certified at confidence 1 - alpha (default one-sided 3 sigma) by the exact single-coherence X-state witness.

    counts: shape (N + 1,), shots per Hamming weight (may be non-integer effective counts); C and its standard
    error sigma_C. For each split a: one-sided Clopper-Pearson upper bounds on shells 0..a-1 and N-a+1..N (poles
    included), one on the mass of the middle block [a, N-a], a Gaussian lower bound on C; Bonferroni over these
    2a + 2 tests and the a grid. Certified if C_lo / 2 > max c_exact over the region (grouped program). c_exact is
    non-decreasing in every population and the dual witness holds on the whole region, so there is no selection
    bias. k_floor: default the 3 sigma depth of the sqrt witness (``confident_depth``) minus 1.
    """
    from .stats import confident_depth, cp_upper

    counts = np.asarray(counts, dtype=float)
    n_shots = float(counts.sum())
    N = len(counts) - 1
    h = N // 2
    if a_grid is None:
        a_grid = tuple(sorted({max(2, min(h, v)) for v in (3, 5, 8, 12, 16, 20, h)}))
    if k_floor is None:
        k_floor = max(1, confident_depth(counts, C, sigma_C, alpha).depth - 1)
    regions = []
    for a in sorted(a_grid, reverse=True):
        n_tests = 2 * a + 2
        al = alpha / (n_tests * len(a_grid))
        Pup = np.zeros(N + 1)
        for w in [*range(0, a), *range(N - a + 1, N + 1)]:
            Pup[w] = cp_upper(counts[w], n_shots, al)
        T = cp_upper(counts[a : N - a + 1].sum(), n_shots, al)
        C_lo = C - float(norm.isf(al)) * sigma_C
        if C_lo > 0:
            regions.append((a, T, C_lo, *region_groups(Pup, a, T)))

    def scan(kf: int) -> XStateDepth | None:
        best: XStateDepth | None = None
        for a, T, C_lo, logQ, group in regions:
            floor = kf if best is None else best.depth
            r = _depth_search(logQ, group, float(np.log(C_lo / 2)), N, floor, False, solver, threads)
            if r is not None and (best is None or r.depth > best.depth):
                best = XStateDepth(r.depth, r.R_outer, None, alpha, a, T, C_lo)
        return best

    return _with_floor(scan, k_floor)
