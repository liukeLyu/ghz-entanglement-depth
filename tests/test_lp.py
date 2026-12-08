"""Thresholds against known values, full LP against the symmetric LP, and an independent exact table."""

from __future__ import annotations

import csv
from fractions import Fraction
from pathlib import Path

import pytest

from ghzdepth import full_lp, symmetric_lp, threshold
from ghzdepth.combinatorics import cut_counts, maximal_shapes, n_cuts, owned_cuts, set_partitions

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize(
    "N, k, x",
    [(4, 2, Fraction(3, 11)), (5, 2, Fraction(5, 21)), (5, 3, Fraction(5, 13)), (8, 4, Fraction(63, 191))],
)
def test_known_thresholds(N: int, k: int, x: Fraction) -> None:
    assert threshold(N, k, exact=True) == x
    assert threshold(N, k) == pytest.approx(float(x), abs=1e-12)


@pytest.mark.parametrize("N", range(2, 21))
def test_closed_forms_at_the_ends(N: int) -> None:
    assert threshold(N, 1, exact=True) == Fraction(1, 2 ** (N - 1) + 1)  # Dur-Cirac
    assert threshold(N, N - 1, exact=True) == Fraction(2 ** (N - 1) - 1, 2**N - 1)  # fidelity 1/2


def test_y_star_not_integer() -> None:
    assert symmetric_lp(7, 3, exact=True).Y == Fraction(35, 2)


@pytest.mark.parametrize("N", range(3, 9))
def test_full_lp_equals_symmetric_lp(N: int) -> None:
    for k in range(1, N):
        full = full_lp(N, k)
        sym = symmetric_lp(N, k, exact=True)
        assert full.Y == pytest.approx(float(sym.Y), rel=1e-9)
        assert full_lp(N, k, maximal_only=True).Y == pytest.approx(full.Y, rel=1e-9)


def test_full_lp_solution_feasible() -> None:
    r = full_lp(6, 3)
    assert r.y.min() >= -1e-12 and r.beta.min() >= -1e-12
    load = [0.0] * len(r.y)
    for p, b in zip(r.partitions, r.beta, strict=True):
        cuts = owned_cuts(p, 6)
        assert r.y[cuts].sum() >= 1 - 1e-9  # dual covers every partition
        for c in cuts:
            load[c] += b
    assert max(load) <= 1 + 1e-9  # primal packs into every cut
    assert r.beta.sum() == pytest.approx(r.Y)


def test_set_partition_counts() -> None:
    # Bell(6) = 203 set partitions, minus the single block
    assert sum(1 for _ in set_partitions(6, 5)) == 202
    assert sum(1 for _ in set_partitions(4, 2)) == 3 + 6 + 1  # (2,2), (2,1,1), (1,1,1,1)


def test_cut_counts_sum() -> None:
    # a partition with m blocks owns 2^(m-1) - 1 cuts
    for lam in [(3, 3, 2), (4, 4), (2, 1, 1, 1), (5, 4, 3, 1)]:
        assert sum(cut_counts(lam, sum(lam))) == 2 ** (len(lam) - 1) - 1
    assert sum(n_cuts(9, s) for s in range(1, 5)) == 2**8 - 1


def test_maximal_shapes() -> None:
    assert maximal_shapes(8, 4) == ((4, 4), (3, 3, 2))  # (4, 3, 1) refines to (4, 4)


def test_exact_table_sample() -> None:
    """Y*(N, k) against 203 values from an independent exact solver over all shapes (see the file header)."""
    with open(DATA / "ystar_sample.csv") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    assert len(rows) > 200
    for row in rows:
        N, k = int(row["N"]), int(row["k"])
        assert symmetric_lp(N, k, exact=True).Y == Fraction(row["Y_star"]), (N, k)
