"""The primal side: an explicit k-producible decomposition reproduces rho(x*)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from ghzdepth import block_ghz_mixture, decomposition, noisy_ghz, threshold


@pytest.mark.parametrize("N, k", [(4, 2), (4, 3), (5, 2), (5, 3), (6, 3)])
def test_decomposition_reconstructs_rho_at_threshold(N: int, k: int) -> None:
    x = threshold(N, k, exact=True)
    d = decomposition(N, k, x, exact=True)
    assert min(d.remainder) >= 0  # exact: the remainder is a mixture of basis states
    assert sum(d.q) + sum(d.remainder) == 1
    assert np.abs(d.matrix() - noisy_ghz(N, float(x))).max() < 1e-15
    tau_part = sum(float(w) * block_ghz_mixture(N, p) for p, w in zip(d.partitions, d.q, strict=True))
    assert np.linalg.eigvalsh(d.matrix() - tau_part).min() >= -1e-15


def test_float_decomposition_below_threshold() -> None:
    x = 0.9 * float(threshold(5, 3))
    d = decomposition(5, 3, x)
    assert np.abs(d.matrix() - noisy_ghz(5, x)).max() < 1e-12


def test_above_threshold_raises() -> None:
    with pytest.raises(ValueError):
        decomposition(4, 2, 0.28)


def test_block_ghz_mixture_is_a_phase_average_of_products() -> None:
    """tau_pi equals the average of products of (|0_b> + w_b |1_b>)/sqrt2 over w_b = i^c_b, sum c_b = 0 mod 4."""
    N, blocks = 5, (0b11000, 0b00110, 0b00001)  # {0,1}{2,3}{4}
    z = np.arange(2**N)
    tau = np.zeros((2**N, 2**N), dtype=complex)
    terms = [c for c in itertools.product(range(4), repeat=len(blocks)) if sum(c) % 4 == 0]
    for c in terms:
        psi = np.ones(2**N, dtype=complex)
        for b, cb in zip(blocks, c, strict=True):
            on = (z & b) == b  # block all ones
            off = (z & b) == 0
            psi *= np.where(off, 1.0, 0.0) + np.where(on, 1j**cb, 0.0)
            psi /= np.sqrt(2)
        tau += np.outer(psi, psi.conj()) / len(terms)
    assert np.abs(tau - block_ghz_mixture(N, blocks)).max() < 1e-15
