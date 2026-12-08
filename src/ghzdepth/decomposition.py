"""Explicit k-producible decomposition of noisy GHZ at x <= x*_k(N) (the primal side of the LP).

For a partition pi with m blocks, tau_pi is the phase average of the product
tensor_b (|0_b> + omega_b |1_b>)/sqrt(2) over phases omega_b = i^{c_b} with sum_b c_b = 0 mod 4.
It is a mixture of products over pi, hence k-producible, and has entries 2^-m on the 2^m
block-constant strings (diagonal) and 2^-m on the GHZ coherence (0^N, 1^N), nothing else.

Given a primal beta (sum of beta_pi over the partitions pi with A in pi is <= 1 for every cut A), set
b_pi = 2 (1 - x) beta_pi / 2^N scaled so that sum_pi b_pi = x, and q_pi = b_pi 2^m / 2. Then

    rho(x) = sum_pi q_pi tau_pi + D,

with D diagonal; D >= 0 is exactly the cut constraint, so D is a mixture of basis states.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray

from .combinatorics import set_partitions, shape_of
from .lp import symmetric_lp


@dataclass(frozen=True)
class Decomposition:
    """rho(x) = sum_i q[i] tau(partitions[i]) + diag(remainder).

    partitions: block masks (site 0 = most significant bit). q: mixing weights.
    remainder: shape (2^N,), the diagonal D (``Fraction`` entries if exact, else float).
    """

    N: int
    k: int
    x: Fraction | float
    partitions: list[tuple[int, ...]]
    q: list[Fraction | float]
    remainder: NDArray[np.object_] | NDArray[np.float64]

    def matrix(self) -> NDArray[np.float64]:
        """Dense sum_i q_i tau_i + diag(D), shape (2^N, 2^N), for comparison with ``noisy_ghz``."""
        rho = np.diag(np.array([float(v) for v in self.remainder]))
        for p, w in zip(self.partitions, self.q, strict=True):
            rho += float(w) * block_ghz_mixture(self.N, p)
        return rho


def block_constant_strings(blocks: tuple[int, ...]) -> list[int]:
    """The 2^m strings that are constant on every block (unions of block masks, incl. 0 and all ones)."""
    out = [0]
    for b in blocks:
        out += [z | b for z in out]
    return out


def block_ghz_mixture(N: int, blocks: tuple[int, ...]) -> NDArray[np.float64]:
    """tau_pi, shape (2^N, 2^N): phase-averaged product of block GHZ states (entries in module docstring)."""
    d = 2**N
    m = len(blocks)
    tau = np.zeros((d, d))
    for z in block_constant_strings(blocks):
        tau[z, z] = 2.0**-m
    tau[0, d - 1] += 2.0**-m
    tau[d - 1, 0] += 2.0**-m
    return tau


def decomposition(N: int, k: int, x: Fraction | float, exact: bool = False) -> Decomposition:
    """k-producible decomposition of rho(x) for 0 <= x <= x*_k(N), from the symmetric LP optimum.

    Each shape weight betabar_lambda is spread uniformly over all partitions of that shape, which
    enumerates set partitions: small N only (N <= 10). With ``exact=True``, pass x as a
    ``Fraction`` (e.g. ``threshold(N, k, exact=True)``); then the remainder is computed exactly and
    checked to be >= 0 entrywise. Raises ValueError if x > x*.
    """
    r = symmetric_lp(N, k, exact=exact)
    Y = r.Y
    if exact:
        x = Fraction(x)
    one = Fraction(1) if exact else 1.0
    if x < 0 or x * 2**N > 2 * Y * (1 - x):  # x <= 2Y/(2^N + 2Y)
        raise ValueError(f"x = {x} is above the threshold x* = {2 * Y / (2**N + 2 * Y)}")
    t = x * 2**N / (2 * (1 - x) * Y)  # scale beta so that sum b = x
    by_shape: dict[tuple[int, ...], list[tuple[int, ...]]] = {lam: [] for lam in r.beta}
    for p in set_partitions(N, k):
        lam = shape_of(p)
        if lam in by_shape:
            by_shape[lam].append(p)
    parts: list[tuple[int, ...]] = []
    q: list[Fraction | float] = []
    d = 2**N
    rem = np.array([(1 - x) * one / d] * d, dtype=object if exact else float)
    rem[0] += x * one / 2
    rem[d - 1] += x * one / 2
    for lam, plist in by_shape.items():
        beta_pi = r.beta[lam] * t / len(plist)
        b = 2 * (1 - x) * beta_pi / d
        for p in plist:
            m = len(p)
            w = b * 2**m / 2
            parts.append(p)
            q.append(w)
            for z in block_constant_strings(p):
                rem[z] -= w / 2**m
    tol = 0 if exact else -1e-12
    if min(rem) < tol:
        raise AssertionError("negative remainder: primal solution infeasible")
    return Decomposition(N, k, x, parts, q, rem)
