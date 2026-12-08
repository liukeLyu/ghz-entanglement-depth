"""Orthogonal checks of the exact single-coherence X-state program (``ghzdepth.xstate``): each test compares it with something
that does not use it.

1. zero tilts: flip-symmetric populations give the exact rational covering LP (SM Corollary 1);
2. closed forms: k = 1 (Ha-Han-Kye, an LP in (log R, s)), damping at k = 1 (R = gamma^(N/2)), white noise at
   k = 1 (Dur-Cirac) and k = N - 1 (fidelity 1/2);
3. small N: the reduced program against the full program over every partition and string (own cvxpy model);
4. second solver: column generation (HiGHS) against CLARABEL and MOSEK on the same programs;
5. invariants: monotone in gamma and k, homogeneity in (P, c), extra non-maximal shapes change nothing;
6. soundness: random k-producible states are never certified deeper than k; the gamma*_25 bisection at N = 100;
7. data: the grouped (confidence-region) program against the shell program, 3 sigma <= point, the IBM claims.

Tolerances (relative): certified brackets must contain the reference value up to 1e-9 (float rounding of the
reference and of the certificates); solver values must agree with exact references to 1e-6, with a second
solver's brackets to 1e-5, and with the numerical witness of the full non-symmetric program to 1e-3.
"""

from __future__ import annotations

import json
import time
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

import ghzdepth.xstate as X
from ghzdepth import (
    confident_xstate_depth,
    damped_ghz_shells,
    damped_ghz_verdict,
    damping_threshold,
    damping_threshold_sqrt,
    threshold,
    witness_value,
    xstate_bounds,
    xstate_depth,
)
from ghzdepth.combinatorics import maximal_shapes, n_cuts, set_partitions
from ghzdepth.lp import exact_cover

DATA = json.loads((Path(__file__).parent / "data" / "bigcats_kingston_N100_raw.json").read_text())
REL = 1e-9  # certificates vs exact references
SOLVER_REL = 1e-6  # solver values vs references
FULL_REL = 1e-3  # numerical (BFGS) witness of the full (non-symmetric) program from CLARABEL duals
SECOND_REL = 1e-5  # raw values of a second solver against the certified brackets of the first
rng = np.random.default_rng(20261129)


def log_shells(logd: NDArray[np.float64]) -> NDArray[np.float64]:
    """log P_w = log C(N, w) + log d_w from per-string log populations (shape (N + 1,))."""
    N = len(logd) - 1
    return logd + np.array([X.log_binom(N, w) for w in range(N + 1)])


def bounds(logd: NDArray[np.float64], logc: float, k: int, solver: str = "HIGHS", **kw: object) -> X.XStateBounds:
    """Certified bracket of c_exact / c for per-string log populations logd and log c."""
    N = len(logd) - 1
    return X.certified_bounds(X.solve_shells(log_shells(logd), logc, N, k, solver=solver, **kw))  # type: ignore[arg-type]


def assert_brackets(b: X.XStateBounds, ref: float) -> None:
    """The certified bracket contains ref and the solver value is within SOLVER_REL of it."""
    assert b.R_inner <= ref * (1 + REL), (b, ref)
    assert b.R_outer >= ref * (1 - REL), (b, ref)
    assert b.R == pytest.approx(ref, rel=SOLVER_REL)


# --------------------------------------------------------------------- flip-symmetric families (log d_w, log c)


def white(N: int, x: float) -> tuple[NDArray[np.float64], float]:
    """x GHZ + (1 - x) I / 2^N."""
    d = np.full(N + 1, (1 - x) / 2**N)
    d[0] += x / 2
    d[N] += x / 2
    return np.log(d), float(np.log(x / 2))


def depolarized(N: int, q: float, p_white: float = 0.0) -> tuple[NDArray[np.float64], float]:
    """Local depolarizing q on each qubit (flip probability e = q/2, coherence factor 1 - q), then white noise."""
    e = q / 2
    w = np.arange(N + 1)
    d = 0.5 * ((1 - e) ** (N - w) * e**w + e ** (N - w) * (1 - e) ** w)
    d = (1 - p_white) * d + p_white / 2**N
    return np.log(d), float(np.log((1 - p_white) * 0.5 * (1 - q) ** N))


def dephased(N: int, r: float, p_white: float) -> tuple[NDArray[np.float64], float]:
    """Local dephasing r (coherence factor 1 - 2r per qubit) mixed with white noise p_white."""
    d = np.full(N + 1, p_white / 2**N)
    d[0] += (1 - p_white) / 2
    d[N] += (1 - p_white) / 2
    return np.log(d), float(np.log((1 - p_white) * 0.5 * (1 - 2 * r) ** N))


def lp_value(logd: NDArray[np.float64], k: int) -> float:
    """min(L_k, p(0^N)), L_k = exact min over symmetric coverings of sum_s y_s N_s d_s (rational arithmetic)."""
    N = len(logd) - 1
    d = np.exp(logd)
    L = exact_cover(N, k, [Fraction(float(n_cuts(N, s) * d[s])) for s in range(1, N // 2 + 1)])[0]
    return min(float(L), float(d[0]))


FAMILIES = {
    "white": lambda N: white(N, 0.3),
    "depolarizing": lambda N: depolarized(N, 0.05),
    "depol+white": lambda N: depolarized(N, 0.02, 0.4),
    "dephasing+white": lambda N: dephased(N, 0.01, 0.6),
}


# 1. ------------------------------------------------------------------------------------------------------------


ZERO_TILT = [
    (N, ks, fam, N > 100 or (N == 100 and fam in ("depolarizing", "dephasing+white")))
    for N, ks in [
        (20, (1, 2, 3, 5, 10, 19)),
        (60, (2, 3, 30, 59)),
        (100, (2, 3, 50, 99)),
        (150, (3, 75, 149)),
        (200, (3, 100, 199)),
    ]
    for fam in FAMILIES
]


@pytest.mark.parametrize(
    "N, ks, family",
    [pytest.param(N, ks, f, marks=pytest.mark.slow) if slow else (N, ks, f) for N, ks, f, slow in ZERO_TILT],
)
def test_zero_tilt_equals_exact_lp(N: int, ks: tuple[int, ...], family: str) -> None:
    """Flip-symmetric populations: the exp-cone optimum equals the exact covering LP (SM Corollary 1)."""
    logd, _ = FAMILIES[family](N)
    for k in ks:
        ref = lp_value(logd, k)
        b = bounds(logd, float(np.log(ref)), k)  # c = the LP value, so the reference is R = 1
        assert_brackets(b, 1.0)


# 2. ------------------------------------------------------------------------------------------------------------


def random_logd(N: int) -> NDArray[np.float64]:
    """Random per-string log populations: log-normal shells with a random tilt and heavier poles."""
    w = np.arange(N + 1)
    logd = rng.normal(0, 1, N + 1) + rng.normal(0, 0.7) * (N - 2 * w)
    logd[0] += rng.uniform(0, 3)
    logd[N] += rng.uniform(0, 3)
    return logd


@pytest.mark.parametrize("N", [3, 5, 10, 20, 50, 100])
def test_k1_closed_form(N: int) -> None:
    """k = 1: the program equals max_s min_w d_w e^{-s(N-2w)} (Ha-Han-Kye, single coherence), an LP in (log R, s)."""
    for _ in range(3):
        logd = random_logd(N)
        logc = float(np.log(X.k1_closed_form(log_shells(logd), 0.0, N)))
        assert_brackets(bounds(logd, logc, 1), 1.0)


@pytest.mark.parametrize("N, gamma", [(10, 0.3), (40, 0.7), (100, 0.5)])
def test_k1_damping_is_gamma_to_half_N(N: int, gamma: float) -> None:
    """Damped GHZ at k = 1: R = gamma^(N/2) < 1 (never separable), analytically."""
    logP, logc = damped_ghz_shells(N, gamma)
    logc += (N / 2) * np.log(gamma)  # c rescaled by gamma^(N/2), so the reference is R = 1
    assert_brackets(X.certified_bounds(X.solve_shells(logP, logc, N, 1)), 1.0)


@pytest.mark.parametrize("N", [12, 60, 100])
def test_white_noise_ends(N: int) -> None:
    """Dur-Cirac x*_1 = 1/(2^(N-1) + 1) and fidelity 1/2 x*_{N-1} = (2^(N-1) - 1)/(2^N - 1): R = 1 at x*."""
    for k, x in ((1, 1 / (2 ** (N - 1) + 1)), (N - 1, (2 ** (N - 1) - 1) / (2**N - 1))):
        assert_brackets(bounds(*white(N, x), k), 1.0)


# 3. ------------------------------------------------------------------------------------------------------------


def full_program(d: NDArray[np.float64], N: int, k: int) -> tuple[float, float, float]:
    """(solver value, inner, outer) of max sum_pi c_pi s.t. sum_pi c_pi e^{<s_pi, t_pi(x)>} <= d(x) for every string x.

    Over every maximal set partition pi (CLARABEL through cvxpy; t_b = +1 if block b is all 0). inner: the solver
    point rescaled into exact feasibility. outer: sum_x lambda_x d(x) / m with lambda the string duals and
    m = min_pi inf_s sum_t lambda_{x(t)} e^{<s, t>} (numerical BFGS minima, so a cross-check, not a certificate).
    """
    import cvxpy as cp
    from cvxpy.constraints.exponential import ExpCone
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    parts = [p for p in set_partitions(N, k) if _maximal(p, k)]
    D = 2**N
    cs = cp.Variable(len(parts), nonneg=True)
    usage: list[list] = [[] for _ in range(D)]
    cons, us, strings = [], [], []
    for j, p in enumerate(parts):
        m = len(p)
        T = np.array([[-1.0 if (r >> b) & 1 else 1.0 for b in range(m)] for r in range(2**m)])
        xs = [sum(p[b] for b in range(m) if (r >> b) & 1) for r in range(2**m)]
        u = cp.Variable(m)
        E = cp.Variable(len(T), nonneg=True)
        cons.append(ExpCone(T @ u, cp.hstack([cs[j]] * len(T)), E))
        for r, x in enumerate(xs):
            usage[x].append(E[r])
        us.append((u, T))
        strings.append(xs)
    idx = [x for x in range(D) if usage[x]]
    dcon = cast(Any, cp.hstack([cp.sum(cp.hstack(usage[x])) for x in idx]) <= d[idx])
    prob = cp.Problem(cp.Maximize(cp.sum(cs)), [*cons, dcon])
    prob.solve(solver="CLARABEL")
    assert prob.status in ("optimal", "optimal_inaccurate"), prob.status
    U = np.zeros(D)
    c = np.maximum(np.asarray(cs.value), 0.0)
    for j, ((u, T), xs) in enumerate(zip(us, strings, strict=True)):
        if c[j] > 0:
            np.add.at(U, xs, c[j] * np.exp(T @ (np.asarray(u.value, dtype=float) / c[j])))
    inner = min(1.0, float(np.min(d[U > 0] / U[U > 0]))) * float(c.sum())
    lam = np.zeros(D)
    dual = np.asarray(dcon.dual_value, dtype=float).ravel()
    lam[idx] = np.maximum(dual, 1e-12 * float(dual.max()))
    m = np.inf
    for (_, T), xs in zip(us, strings, strict=True):
        ll = np.log(lam[xs])
        r = minimize(lambda s, ll=ll, T=T: float(cast(Any, logsumexp(ll + T @ s))), np.zeros(T.shape[1]), method="BFGS")
        m = min(m, float(np.exp(r.fun)))
    return float(cast(Any, prob.value)), inner, float(lam @ d) / m


def _maximal(p: tuple[int, ...], k: int) -> bool:
    s = sorted(b.bit_count() for b in p)
    return s[0] + s[1] > k


def small_states(N: int) -> list[NDArray[np.float64]]:
    """Per-string log populations: random symmetric diagonals, damping, dephasing + white, damping + white."""
    out = [random_logd(N) for _ in range(2)]
    for g in (0.3, 0.6):
        out.append(damped_ghz_shells(N, g)[0] - np.array([X.log_binom(N, w) for w in range(N + 1)]))
    out.append(dephased(N, 0.0, 0.5)[0])
    lp, _ = damped_ghz_shells(N, 0.3)
    dd = np.exp(lp - np.array([X.log_binom(N, w) for w in range(N + 1)]))
    out.append(np.log(0.6 * dd + 0.4 / 2**N))
    return out


@pytest.mark.parametrize("N", [3, 4, 5, pytest.param(6, marks=pytest.mark.slow)])
def test_reduced_vs_full_program(N: int) -> None:
    """Reduced symmetric program = full program over all partitions and strings (independent model and solver)."""
    weights = np.array([bin(x).count("1") for x in range(2**N)])
    for logd in small_states(N):
        logd = logd - np.max(logd)  # populations O(1)
        d = np.exp(logd)[weights]
        for k in range(1, N):
            _, full_inner, full_outer = full_program(d, N, k)
            b = bounds(logd, 0.0, k)  # c = 1: R is the optimum itself
            assert full_inner <= b.R_outer * (1 + REL), (N, k, b, full_inner)  # a feasible full point vs the witness
            assert b.R_inner <= full_outer * (1 + FULL_REL), (N, k, b, full_outer)  # and vice versa (numerical)
            # (the raw full solver value is not compared: CLARABEL is off by up to ~0.2% on these spread populations)


# 4. ------------------------------------------------------------------------------------------------------------


def _mosek_ok() -> bool:
    import cvxpy as cp

    if "MOSEK" not in cp.installed_solvers():
        return False
    try:
        X.solve_shells(*white(4, 0.3), 4, 2, solver="MOSEK")
    except Exception:
        return False
    return True


SECOND_SOLVERS = ["CLARABEL", pytest.param("MOSEK", marks=pytest.mark.skipif(not _mosek_ok(), reason="no MOSEK"))]
CASES = [
    ("damped", 20, 5, 0.55, False),
    ("damped", 40, 10, 0.52, True),
    ("random", 30, 7, None, False),
    pytest.param(("damped", 100, 50, 0.2666, False), marks=pytest.mark.slow),
    pytest.param(("ibm", 100, 33, None, False), marks=pytest.mark.slow),
]


@pytest.mark.parametrize("solver", SECOND_SOLVERS)
@pytest.mark.parametrize(
    "case", CASES, ids=["damped-N20-k5", "pinned-N40-k10", "random-N30-k7", "damped-N100-k50", "ibm-N100-k33"]
)
def test_second_solver(solver: str, case: tuple) -> None:
    """Column generation (HiGHS) and an interior-point conic solver: each value lies in both certified brackets."""
    kind, N, k, g, pinned = case
    if kind == "damped":
        logP, logc = damped_ghz_shells(N, g)
    elif kind == "random":
        logP = log_shells(random_logd(N))
        logc = float(np.log(X.k1_closed_form(logP, 0.0, N)))
    else:
        logP, logc = np.log(np.array(DATA["P_weight"])), float(np.log(DATA["C"] / 2))
    a = X.certified_bounds(X.solve_shells(logP, logc, N, k, pinned=pinned))
    b = X.certified_bounds(X.solve_shells(logP, logc, N, k, pinned=pinned, solver=solver))
    assert max(a.R_inner, b.R_inner) <= min(a.R_outer, b.R_outer) * (1 + REL)
    for v in (a.R, b.R):
        assert max(a.R_inner, b.R_inner) * (1 - SECOND_REL) <= v <= min(a.R_outer, b.R_outer) * (1 + SECOND_REL)


def test_solver_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A conic solver that errors or returns no optimum raises instead of returning a value."""
    import cvxpy as cp
    from cvxpy.error import SolverError

    logP, logc = damped_ghz_shells(12, 0.5)

    def failing(self: cp.Problem, *a: object, **k: object) -> None:
        raise SolverError("stalled")

    monkeypatch.setattr(cp.Problem, "solve", failing)
    with pytest.raises(RuntimeError):
        X.solve_shells(logP, logc, 12, 3, solver="CLARABEL")


# 5. ------------------------------------------------------------------------------------------------------------


def test_monotone_in_gamma() -> None:
    """More damping, more k-producible: R(gamma) is non-decreasing (certified, bracket to bracket)."""
    N, k = 20, 5
    bs = []
    for g in np.linspace(0.3, 0.8, 11):
        logP, logc = damped_ghz_shells(N, float(g))
        bs.append(X.certified_bounds(X.solve_shells(logP, logc, N, k)))
    assert all(a.R_inner <= b.R_outer * (1 + REL) for a, b in zip(bs, bs[1:], strict=False))
    assert all(a.R <= b.R * (1 + SOLVER_REL) for a, b in zip(bs, bs[1:], strict=False))


@pytest.mark.parametrize("N, gamma", [(12, 0.5), (20, 0.45)])
def test_monotone_in_k(N: int, gamma: float) -> None:
    """Larger blocks allowed, larger coherence: R(k) is non-decreasing in k."""
    logP, logc = damped_ghz_shells(N, gamma)
    bs = [X.certified_bounds(X.solve_shells(logP, logc, N, k)) for k in range(1, N)]
    assert all(a.R_inner <= b.R_outer * (1 + REL) for a, b in zip(bs, bs[1:], strict=False))


def test_homogeneity() -> None:
    """c_exact(t P) = t c_exact(P): scaling P and c together leaves R unchanged; scaling P alone scales R by t."""
    N, k = 20, 5
    logP, logc = damped_ghz_shells(N, 0.55)
    base = X.certified_bounds(X.solve_shells(logP, logc, N, k))
    for t in (1e-80, 1e-3, 1e3, 1e80):
        same = X.certified_bounds(X.solve_shells(logP + np.log(t), logc + np.log(t), N, k))
        assert same.R == pytest.approx(base.R, rel=SOLVER_REL)
    for t in (0.5, 3.0):
        b = X.certified_bounds(X.solve_shells(logP + np.log(t), logc, N, k))
        assert b.R_inner <= t * base.R_outer * (1 + REL) and t * base.R_inner <= b.R_outer * (1 + REL)


def all_shapes(n: int, k: int) -> tuple[tuple[int, ...], ...]:
    """Every integer partition of n into >= 2 parts, all <= k (maximal or not)."""
    out: list[tuple[int, ...]] = []

    def rec(rem: int, maxp: int, parts: list[int]) -> None:
        if rem == 0:
            if len(parts) >= 2:
                out.append(tuple(parts))
            return
        for p in range(min(rem, maxp), 0, -1):
            rec(rem - p, p, parts + [p])

    rec(n, k, [])
    return tuple(out)


@pytest.mark.parametrize("N, k", [(10, 3), (12, 5), (14, 4)])
def test_non_maximal_shapes_change_nothing(monkeypatch: pytest.MonkeyPatch, N: int, k: int) -> None:
    """Solving (and certifying) over every allowed shape, not only maximal ones, gives the same value."""
    logP, logc = damped_ghz_shells(N, 0.5)
    base = X.certified_bounds(X.solve_shells(logP, logc, N, k))
    extra = all_shapes(N, k)
    assert len(extra) > len(maximal_shapes(N, k))
    monkeypatch.setattr(X, "maximal_shapes", lambda n, kk: all_shapes(n, kk))
    ext = X.certified_bounds(X.solve_shells(logP, logc, N, k))
    assert ext.R == pytest.approx(base.R, rel=SOLVER_REL)
    assert max(base.R_inner, ext.R_inner) <= min(base.R_outer, ext.R_outer) * (1 + REL)


# 6. ------------------------------------------------------------------------------------------------------------


def block_product(N: int, blocks: tuple[int, ...]) -> NDArray[np.complex128]:
    """Random pure product over the blocks: each block a tilted block GHZ a|0..0> + b|1..1> plus a random part."""
    psi = np.ones(2**N, dtype=complex)
    z = np.arange(2**N)
    for blk in blocks:
        sites = [i for i in range(N) if blk >> (N - 1 - i) & 1]
        m = len(sites)
        v = 0.2 * (rng.normal(size=2**m) + 1j * rng.normal(size=2**m))
        th = rng.uniform(0.05, 1.5)  # tilt: |a/b| = tan(th)
        v[0] += np.sin(th)
        v[-1] += np.cos(th)
        v /= np.linalg.norm(v)
        sub = np.zeros(2**N, dtype=int)
        for i in sites:
            sub = 2 * sub + (z >> (N - 1 - i) & 1)
        psi *= v[sub]
    return psi


@pytest.mark.parametrize("N", [5, 6, 7, pytest.param(8, marks=pytest.mark.slow)])
def test_k_producible_never_certified_deeper(N: int) -> None:
    """Mixtures of block products (blocks <= k, random tilts) plus white noise: never certified at depth > k."""
    weights = np.array([bin(x).count("1") for x in range(2**N)])
    for k in range(1, N):
        parts = [p for p in set_partitions(N, k)]
        for _ in range(3):
            probs = rng.dirichlet(np.ones(3))
            pops, coh = np.zeros(2**N), 0j
            for p in probs:
                psi = block_product(N, parts[rng.integers(len(parts))])
                pops += p * np.abs(psi) ** 2
                coh += p * psi[0] * np.conj(psi[-1])
            pops = 0.95 * pops + 0.05 / 2**N
            c = 0.95 * abs(coh)
            P = np.bincount(weights, weights=pops, minlength=N + 1).astype(np.float64)
            assert xstate_bounds(P, c, k).R_outer >= 1.0, (N, k)
            assert xstate_depth(P, 2 * c, k_floor=1).depth <= k


def test_sqrt_threshold_n100_k25() -> None:
    """Coverings without tilts: gamma_sqrt = Y*^(-2/N) = 0.350 at N = 100, k = 25 (paper), and the sqrt witness of
    ``ghzdepth.witness`` on the damped weight distribution flips sign there."""
    N, k = 100, 25
    g = damping_threshold_sqrt(N, k)
    assert round(g, 3) == 0.350
    for gg, sign in ((g * (1 - 1e-6), -1), (g * (1 + 1e-6), 1)):
        logP, logc = damped_ghz_shells(N, gg)
        assert np.sign(witness_value(np.exp(logP), float(np.exp(logc)), k)) == sign


def test_wrong_bracket_raises() -> None:
    """damping_threshold certifies both ends of a given bracket: a bracket entirely below gamma* raises."""
    with pytest.raises(RuntimeError):
        damping_threshold(20, 5, bracket=(0.3, 0.35))


@pytest.mark.slow
def test_damping_threshold_n100_k25() -> None:
    """gamma*_25(100) = 0.497 (paper): every bisection step certified, brackets enclose the solver value and are
    tight; gaps printed (run with -s)."""
    t0 = time.time()
    th = damping_threshold(100, 25, bracket=(0.48, 0.52), tol=2.5e-4)
    assert round(th.lo, 3) == round(th.hi, 3) == 0.497
    for v in th.steps:
        assert v.pinned and v.window < 1e-14  # sqrt(2 delta): 6e-16 at gamma*, 6e-15 at gamma = 0.52
        if v.gamma in (th.lo, th.hi):
            assert v.window < 1e-15  # the paper's "at most 1e-15 at N = 100"
        assert v.R_inner <= v.R * (1 + REL) and v.R <= v.R_outer * (1 + SOLVER_REL)
        gap = (v.R_outer - v.R_inner) / v.R_outer
        assert gap < 1e-4
        print(f"gamma={v.gamma:.6f} kprod={v.kprod} R_inner={v.R_inner:.10f} R_outer={v.R_outer:.10f} gap={gap:.1e}")
    print(f"gamma*_25(100) in [{th.lo:.6f}, {th.hi:.6f}] ({time.time() - t0:.0f} s)")


def test_damping_threshold_small() -> None:
    """Bisection without a bracket at N = 20, k = 10: lands inside the certified verdicts around the result."""
    th = damping_threshold(20, 10, tol=1e-3)
    assert th.hi - th.lo <= 1e-3
    assert not damped_ghz_verdict(20, 10, th.lo).kprod and damped_ghz_verdict(20, 10, th.hi).kprod


# 7. ------------------------------------------------------------------------------------------------------------


def test_grouped_region_brackets() -> None:
    """Grouping the middle shells into one capacity T = their total mass is a relaxation (R_region >= R_point), and
    the region optimum is attained by a distribution: re-solving the shell program at the populations that the
    region solution uses (middle shells filled to T) gives at least the region's inner value."""
    N, k, a = 16, 4, 4
    P = np.exp(damped_ghz_shells(N, 0.4)[0])
    P = 0.8 * P + 0.2 * np.array([comb(N, w) for w in range(N + 1)]) / 2**N
    c = 0.5 * np.sqrt(P[0] * P[N])
    point = X.certified_bounds(X.solve_xstate(*X.point_groups(P), float(np.log(c)), N, k))
    logQ, group = X.region_groups(P, a, float(P[a : N - a + 1].sum()))
    reg_sol = X.solve_xstate(logQ, group, float(np.log(c)), N, k)
    reg = X.certified_bounds(reg_sol)
    assert point.R_inner <= reg.R_outer * (1 + REL)
    use = np.exp(X._shell_log_usage(reg_sol, reg_sol.y, reg_sol.s))  # F_w of the region point, in units of 1
    Pm = P.copy()
    mid = slice(a, N - a + 1)
    Pm[mid] = use[mid] * P[mid].sum() / use[mid].sum()
    back = X.certified_bounds(X.solve_xstate(*X.point_groups(Pm), float(np.log(c)), N, k))
    assert reg.R_inner <= back.R_outer * (1 + REL)
    assert back.R_inner <= reg.R_outer * (1 + REL)  # Pm lies in the region


def sampled_counts(N: int, gamma: float, p_white: float, shots: int) -> tuple[NDArray[np.float64], float, float]:
    """Multinomial Hamming-weight counts of damped GHZ + white noise, C and a 1 percent standard error."""
    P = np.exp(damped_ghz_shells(N, gamma)[0])
    P = (1 - p_white) * P + p_white * np.array([comb(N, w) for w in range(N + 1)]) / 2**N
    C = (1 - p_white) * (1 - gamma) ** (N / 2)
    return rng.multinomial(shots, P / P.sum()).astype(float), C, 0.01 * C


@pytest.mark.parametrize("N, gamma, p_white", [(12, 0.3, 0.05), (16, 0.45, 0.02)])
def test_confidence_never_exceeds_point(N: int, gamma: float, p_white: float) -> None:
    counts, C, sC = sampled_counts(N, gamma, p_white, 20000)
    point = xstate_depth(counts / counts.sum(), C, k_floor=1)
    conf = confident_xstate_depth(counts, C, sC, k_floor=1)
    assert conf.depth <= point.depth
    assert point.depth >= 2


@pytest.mark.slow
def test_ibm_point_estimate() -> None:
    """IBM raw 100-qubit data: depth >= 34 at the point estimate; at k = 34 a 34-producible state reproduces P_w
    and C (inner certificate >= 1), so no criterion reading only these numbers certifies more."""
    r = xstate_depth(np.array(DATA["P_weight"]), DATA["C"])
    assert r.depth == 34
    assert r.R_outer is not None and r.R_outer < 1
    assert r.R_inner_at_D is not None and r.R_inner_at_D >= 1


@pytest.mark.slow
def test_ibm_three_sigma() -> None:
    """IBM raw data at one-sided 3 sigma: depth >= 29 (paper Table, "Ours"), and never above the point estimate."""
    counts = np.array(DATA["P_weight"]) * DATA["n_eff"]
    r = confident_xstate_depth(counts, DATA["C"], DATA["sigma_C"])
    assert r.depth == 29
    assert r.R_outer is not None and r.R_outer < 1


def test_threshold_reference_sanity() -> None:
    """The white-noise reference used above: x*_k from the package LP is where the single-coherence X-state program has R = 1."""
    N, k = 16, 5
    x = float(threshold(N, k, exact=True))
    assert_brackets(bounds(*white(N, x), k), 1.0)
