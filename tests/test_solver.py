"""Orthogonal checks of the covering-LP solver: each test attacks a different way it could be wrong.

A. rows: three independent constructions of the coverage counts n_lambda(s) agree;
B. reduction: the exact y covers every allowed shape, not only the maximal ones;
C. backends: SoPlex, the built-in rational simplex and HiGHS agree on random instances, including
   costs spread over hundreds of orders of magnitude (the regime of the float and SoPlex bugs);
D. scaling: multiplying the costs by 10^(+-80) multiplies the optimum exactly;
E. fallbacks: no SoPlex, failing SoPlex, or a wrong HiGHS answer still give the exact optimum;
F. invariants: Y* is non-decreasing in k and lies between the two analytic bounds of the law;
G. cutting planes: a one-shape start, one shape added per round, gives the same optimum;
H. float path: best_cover(N_s) equals the exact Y* at large N (slow).
"""

from __future__ import annotations

import random
from fractions import Fraction
from math import ceil, comb

import numpy as np
import pytest
from scipy.optimize import OptimizeResult, linprog

import ghzdepth.lp as lp
from ghzdepth.combinatorics import (
    cut_counts,
    maximal_shape_rows,
    maximal_shapes,
    n_cuts,
    owned_cuts,
    set_partitions,
    shape_of,
)
from ghzdepth.exact import exact_covering_lp, soplex_covering_lp, verify_certificate
from ghzdepth.lp import best_cover, exact_cover, symmetric_lp

HAS_SOPLEX = __import__("shutil").which("soplex") is not None


def all_shapes(n: int, k: int) -> list[tuple[int, ...]]:
    """Every integer partition of n with >= 2 parts, all <= k (maximal or not)."""
    out: list[tuple[int, ...]] = []

    def rec(rem: int, maxp: int, parts: list[int]) -> None:
        if rem == 0:
            if len(parts) >= 2:
                out.append(tuple(parts))
            return
        for p in range(min(rem, maxp), 0, -1):
            rec(rem - p, p, parts + [p])

    rec(n, k, [])
    return out


def Ns(n: int) -> list[int]:
    return [n_cuts(n, s) for s in range(1, n // 2 + 1)]


# A. rows ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("N", [*range(3, 10), pytest.param(10, marks=pytest.mark.slow), pytest.param(11, marks=pytest.mark.slow)])
def test_rows_three_ways(N: int) -> None:
    """Incremental float rows = big-int cut_counts = brute-force count of owned cuts by size."""
    for k in range(1, N):
        rows = list(maximal_shape_rows(N, k))
        assert tuple(sh for sh, _ in rows) == maximal_shapes(N, k)
        for sh, row in rows:
            assert [int(v) for v in row] == cut_counts(sh, N)
        brute: dict[tuple[int, ...], list[int]] = {}
        for p in set_partitions(N, k):
            counts = [0] * (N // 2)
            for c in owned_cuts(p, N):
                side = (c + (1 << (N - 1))).bit_count()
                counts[min(side, N - side) - 1] += 1
            brute.setdefault(shape_of(p), counts)
            assert brute[shape_of(p)] == counts  # same shape, same counts
        for sh, _ in rows:
            assert brute[sh] == cut_counts(sh, N)


# B. reduction to maximal shapes ----------------------------------------------------------------


@pytest.mark.parametrize("N", [6, 9, 14, 20, 27])
def test_exact_y_covers_every_shape(N: int) -> None:
    for k in range(1, N):
        r = symmetric_lp(N, k, exact=True)
        y = [r.y[s] for s in range(1, N // 2 + 1)]
        for sh in all_shapes(N, k):
            assert sum(Fraction(a) * v for a, v in zip(cut_counts(sh, N), y, strict=True)) >= 1, (N, k, sh)


# C. backends -----------------------------------------------------------------------------------


def random_instance(rng: random.Random, spread: int) -> tuple[list[list[int]], list[Fraction]]:
    """A random sub-LP: some maximal shapes of a random (N, k), costs 10^U(-spread, 0) as Fractions."""
    N = rng.randint(8, 40)
    k = rng.randint(2, N - 1)
    shapes = list(maximal_shapes(N, k))
    pick = rng.sample(shapes, min(len(shapes), rng.randint(1, 30)))
    cost = [Fraction(10.0 ** rng.uniform(-spread, 0)) for _ in range(N // 2)]
    return [cut_counts(sh, N) for sh in pick], cost


@pytest.mark.parametrize("spread", [0, 30, 120])
def test_backends_agree_on_random_instances(spread: int) -> None:
    rng = random.Random(spread)
    for _ in range(25):
        counts, cost = random_instance(rng, spread)
        Y, y, B = exact_covering_lp(counts, cost)
        verify_certificate(counts, cost, y, B, Y)  # type: ignore[arg-type]
        if HAS_SOPLEX:  # SoPlex may give up at extreme dynamic range, but must never return a wrong value
            try:
                assert soplex_covering_lp(counts, cost)[0] == Y
            except RuntimeError:
                assert spread > 30

        if spread == 0:  # HiGHS is only trusted at modest dynamic range
            A = np.array(counts, float)
            res = linprog(np.array([float(c) for c in cost]), A_ub=-A, b_ub=-np.ones(len(A)), method="highs")
            assert res.fun == pytest.approx(float(Y), rel=1e-9)


# D. scaling ------------------------------------------------------------------------------------


@pytest.mark.parametrize("N, k", [(30, 7), (60, 13), (100, 25)])
def test_exact_scale_invariance(N: int, k: int) -> None:
    base = Ns(N)
    Y = exact_cover(N, k, base)[0]
    for e in (-80, 80):
        c = Fraction(10) ** e
        assert exact_cover(N, k, [c * v for v in base])[0] == c * Y


def test_best_cover_scale_invariance() -> None:
    N, k = 100, 25
    g = np.array(Ns(N), float) / 2.0**N  # white-noise costs, ~1e-30 .. 1
    v0 = best_cover(N, k, g)[0]
    for c in (1e-150, 1e150):
        assert best_cover(N, k, c * g)[0] == pytest.approx(c * v0, rel=1e-9)


# E. fallbacks ----------------------------------------------------------------------------------


def test_no_soplex_same_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    ref = symmetric_lp(80, 11, exact=True).Y
    monkeypatch.setattr(lp.shutil, "which", lambda _name: None)
    assert symmetric_lp(80, 11, exact=True).Y == ref


def test_failing_soplex_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    ref = symmetric_lp(80, 11, exact=True).Y

    def broken(*_a: object, **_k: object) -> None:
        raise RuntimeError("SoPlex did not report an optimal solution")

    monkeypatch.setattr(lp, "soplex_covering_lp", broken)
    assert symmetric_lp(80, 11, exact=True).Y == ref


def test_wrong_highs_answer_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """A suboptimal float solution (with useless duals) must not be returned."""
    N, k = 60, 9
    exact = float(symmetric_lp(N, k).Y)

    def bad_linprog(c: np.ndarray, A_ub: np.ndarray, **_k: object) -> OptimizeResult:
        x = np.ones(len(c))  # feasible but far from optimal
        return OptimizeResult(status=0, x=x, fun=float(c @ x), ineqlin=OptimizeResult(marginals=np.zeros(len(A_ub))))

    monkeypatch.setattr(lp, "linprog", bad_linprog)
    assert best_cover(N, k, np.array(Ns(N), float))[0] == pytest.approx(exact, rel=1e-12)


# F. invariants ---------------------------------------------------------------------------------


@pytest.mark.parametrize("N", [10, 25, 40, 64])
def test_monotone_in_k(N: int) -> None:
    Ys = [symmetric_lp(N, k, exact=True).Y for k in range(1, N)]
    assert all(a <= b for a, b in zip(Ys, Ys[1:], strict=False))


@pytest.mark.parametrize("N", [24, 50, 90, pytest.param(130, marks=pytest.mark.slow)])
def test_analytic_bounds_of_the_law(N: int) -> None:
    """binom(N, g)/nu <= Y* <= sum_{s <= g} N_s, with m = ceil(N/k) blocks and g = floor(N/m) (SM)."""
    for k in range(2, N // 2):
        m = ceil(N / k)
        g = N // m
        upper = sum(n_cuts(N, s) for s in range(1, min(g, N // 2) + 1))
        Y = symmetric_lp(N, k, exact=True).Y
        assert Y <= upper, (N, k)
        n_big = N - m * g  # blocks of size g + 1
        if 2 * g < N and g + 1 <= k and m >= 3:
            assert Y >= Fraction(comb(N, g), m - n_big), (N, k)


@pytest.mark.parametrize("N", [60, 120, 200])
def test_closed_forms_at_the_ends_large_N(N: int) -> None:
    assert lp.threshold(N, 1, exact=True) == Fraction(1, 2 ** (N - 1) + 1)
    assert lp.threshold(N, N - 1, exact=True) == Fraction(2 ** (N - 1) - 1, 2**N - 1)


# G. cutting-plane loop -------------------------------------------------------------------------


@pytest.mark.parametrize("N, k", [(40, 7), (70, 12), (100, 17)])
def test_cutting_planes_from_one_shape(N: int, k: int) -> None:
    assert exact_cover(N, k, Ns(N), seed=1, add=1)[0] == exact_cover(N, k, Ns(N))[0]


# H. float path at large N ----------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("N", [60, 80, 100, 120])
def test_best_cover_equals_exact_for_every_k(N: int) -> None:
    g = np.array(Ns(N), float)
    for k in range(1, N):
        assert best_cover(N, k, g)[0] == pytest.approx(float(symmetric_lp(N, k).Y), rel=1e-9), (N, k)


def test_exact_cover_extreme_dynamic_range() -> None:
    """Costs over ~150 orders of magnitude: exact_cover (SoPlex, or its fallback) = rational simplex on all shapes."""
    rng = random.Random(7)
    N, k = 40, 9
    cost = [Fraction(10.0 ** rng.uniform(-150, 0)) for _ in range(N // 2)]
    ref = exact_covering_lp([cut_counts(sh, N) for sh in maximal_shapes(N, k)], cost)[0]
    assert exact_cover(N, k, cost)[0] == ref
