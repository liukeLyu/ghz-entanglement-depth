"""Witness operator identities and the data-level witness on states of known depth."""

from __future__ import annotations

from math import comb

import numpy as np
import pytest
from numpy.typing import NDArray

from ghzdepth import (
    certified_depth,
    certified_depth_from_PC,
    confident_depth_from_PC,
    noisy_ghz,
    symmetric_lp,
    threshold,
    weight_distribution,
    witness_operator,
    witness_value,
    y_from_sizes,
)
from ghzdepth.combinatorics import set_partitions

rng = np.random.default_rng(1)


def test_trace_identity() -> None:
    """Tr(W_y rho(x)) = 2Y(1-x)/2^N - x for arbitrary nonnegative y."""
    for N in range(2, 7):
        y = rng.random((1 << (N - 1)) - 1)
        x = rng.random()
        W = witness_operator(N, y)
        assert np.trace(W @ noisy_ghz(N, x)) == pytest.approx(2 * y.sum() * (1 - x) / 2**N - x, abs=1e-13)


def product_over(N: int, blocks: tuple[int, ...]) -> NDArray[np.complex128]:
    """Random pure state that is a product over the blocks (site 0 = most significant bit)."""
    psi = np.ones(2**N, dtype=complex)
    z = np.arange(2**N)
    for b in blocks:
        sites = [i for i in range(N) if b >> (N - 1 - i) & 1]
        v = rng.normal(size=2 ** len(sites)) + 1j * rng.normal(size=2 ** len(sites))
        v /= np.linalg.norm(v)
        sub = np.zeros(2**N, dtype=int)
        for i in sites:
            sub = 2 * sub + (z >> (N - 1 - i) & 1)
        psi *= v[sub]
    return psi


@pytest.mark.parametrize("N, k", [(4, 2), (5, 2), (5, 3), (6, 3)])
def test_witness_nonnegative_on_products(N: int, k: int) -> None:
    W = witness_operator(N, y_from_sizes(N, symmetric_lp(N, k).y))
    for p in set_partitions(N, k):
        psi = product_over(N, p)
        assert np.vdot(psi, W @ psi).real >= -1e-12


def noisy_ghz_weights(N: int, x: float) -> NDArray[np.float64]:
    """Hamming-weight distribution of rho(x)."""
    P = (1 - x) * np.array([comb(N, w) for w in range(N + 1)], dtype=float) / 2**N
    P[0] += x / 2
    P[N] += x / 2
    return P


@pytest.mark.parametrize("N, k", [(4, 2), (6, 3), (8, 4), (10, 3)])
def test_noisy_ghz_detected_exactly_above_threshold(N: int, k: int) -> None:
    x = float(threshold(N, k, exact=True))
    for form in ("sqrt", "linear"):
        above, below = x * (1 + 1e-6), x * (1 - 1e-6)
        assert witness_value(noisy_ghz_weights(N, above), above / 2, k, form) < 0
        assert witness_value(noisy_ghz_weights(N, below), below / 2, k, form) > 0
        assert certified_depth(noisy_ghz_weights(N, above), above / 2, form) >= k + 1
        assert certified_depth(noisy_ghz_weights(N, below), below / 2, form) <= k


def test_random_k_producible_never_certified_above_k() -> None:
    N = 6
    for k in (1, 2, 3, 4):
        parts = list(set_partitions(N, k))
        for _ in range(20):
            probs = rng.dirichlet(np.ones(4))
            pops = np.zeros(2**N)
            c = 0j
            for p in probs:
                psi = product_over(N, parts[rng.integers(len(parts))])
                pops += p * np.abs(psi) ** 2
                c += p * psi[0] * np.conj(psi[-1])
            assert certified_depth(weight_distribution(pops), abs(c)) <= k


def test_weight_distribution() -> None:
    P = weight_distribution(np.diag(noisy_ghz(3, 0.0)))
    assert np.allclose(P, [1 / 8, 3 / 8, 3 / 8, 1 / 8])


def test_two_number_criterion() -> None:
    # F > 1/2 <=> C > 1 - P <=> depth > N/2 (m = 2); pure GHZ certifies full depth
    assert certified_depth_from_PC(1.0, 1.0, 12) == 12
    assert certified_depth_from_PC(0.0, 0.0, 12) == 1
    # a valid but weaker test than the full witness: never beyond the exact depth of noisy GHZ
    N = 10
    for x in (0.2, 0.35, 0.5, 0.7):
        d = certified_depth_from_PC(x + (1 - x) * 2 / 2**N, x, N)
        assert d == 1 or x > threshold(N, d - 1)
        assert d <= certified_depth(noisy_ghz_weights(N, x), x / 2, "linear")


def test_confident_two_number_criterion() -> None:
    # zero error bars give the point test; error bars only lower the depth; one of sigma_P, n_shots is needed
    for P, C, N in ((0.533, 0.416, 12), (0.585, 0.211, 20), (0.9, 0.8, 30)):
        assert confident_depth_from_PC(P, C, N, 0.0, sigma_P=0.0) == certified_depth_from_PC(P, C, N)
        assert confident_depth_from_PC(P, C, N, 0.01, n_shots=1000) <= certified_depth_from_PC(P, C, N)
    with pytest.raises(ValueError):
        confident_depth_from_PC(0.5, 0.4, 12, 0.01)
