"""The cut-covering witness, as a dense operator and as a test on measured data.

Witness. Let y >= 0 cover every allowed partition (sum of y_A over the cuts A in pi is
>= 1 for every pi with >= 2 blocks of size <= k). Then every k-producible sigma satisfies

    (sqrt form)    |sigma(0^N, 1^N)| <= sum_A y_A sqrt(sigma(z_A) sigma(zbar_A)),
    (linear form)  |sigma(0^N, 1^N)| <= sum_A y_A (sigma(z_A) + sigma(zbar_A)) / 2,

with sigma(z) the population of string z, z_A the string that is 0 on A and 1 on A^c, and zbar_A
its bit flip. The linear form follows from the sqrt form by AM-GM. A violation certifies
entanglement depth > k.

Data given as a Hamming-weight distribution. Let P[w] be the probability of Hamming weight w
(number of 1s), w = 0 .. N, and c = |rho(0^N, 1^N)| = C/2, with C the amplitude of the parity
oscillation. For a symmetric covering (y_A = y_s for every cut of smaller side s), the strings
z_A, zbar_A over the cuts of size s < N/2 run once over all strings of weight s and N - s, so by
Cauchy-Schwarz

    sum_{|A| = s} sqrt(sigma(z_A) sigma(zbar_A)) <= sqrt(P_s P_{N-s}) =: g_s,

and at s = N/2, by AM-GM, the sum is <= P_{N/2} / 2 =: g_{N/2}. The linear form uses
g_s = (P_s + P_{N-s}) / 2 instead. Hence c > V_k(g) = min_y sum_s y_s g_s over symmetric coverings
rigorously certifies depth > k from (P, c) alone, for any state with these data. No assumption on
the state is made: no permutation symmetry and no single-coherence X-state form.
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .lp import best_cover

Form = Literal["sqrt", "linear"]


def ghz_state(N: int) -> NDArray[np.float64]:
    """|GHZ_N> = (|0...0> + |1...1>)/sqrt(2), shape (2^N,)."""
    psi = np.zeros(2**N)
    psi[0] = psi[-1] = 2**-0.5
    return psi


def noisy_ghz(N: int, x: float) -> NDArray[np.float64]:
    """rho(x) = x |GHZ_N><GHZ_N| + (1 - x) I / 2^N, shape (2^N, 2^N)."""
    g = ghz_state(N)
    return x * np.outer(g, g) + (1 - x) * np.eye(2**N) / 2**N


def y_from_sizes(N: int, y_s: Mapping[int, Fraction | float] | NDArray[np.float64]) -> NDArray[np.float64]:
    """Per-cut weights, shape (2^(N-1) - 1,), from symmetric weights y_s (s = 1 .. N // 2).

    ``y_s`` is a dict {s: y_s} (as in ``SymmetricLPResult.y``) or an array whose entry s - 1 is y_s.
    Cut index convention: see ``ghzdepth.combinatorics``.
    """
    if isinstance(y_s, Mapping):
        ys = np.array([float(y_s[s]) for s in range(1, N // 2 + 1)])
    else:
        ys = np.asarray(y_s, dtype=float)
    masks = np.arange(1 << (N - 1), (1 << N) - 1)  # side A containing site 0
    size = np.array([int(m).bit_count() for m in masks])
    return ys[np.minimum(size, N - size) - 1]


def witness_operator(N: int, y: NDArray[np.float64]) -> NDArray[np.float64]:
    """W_y = sum_A y_A (|z_A><z_A| + |zbar_A><zbar_A|) - (|0^N><1^N| + |1^N><0^N|), shape (2^N, 2^N).

    y: shape (2^(N-1) - 1,), one weight per unordered cut (``y_from_sizes`` builds it from y_s).
    If y covers every allowed partition, Tr(W_y sigma) >= 0 for every k-producible sigma; on noisy GHZ,
    Tr(W_y rho(x)) = 2 Y (1 - x) / 2^N - x with Y = sum_A y_A. Dense, so small N only.
    """
    y = np.asarray(y, dtype=float)
    if y.shape != ((1 << (N - 1)) - 1,):
        raise ValueError("y must have one entry per cut, shape (2^(N-1) - 1,)")
    d = 2**N
    A = np.arange(1 << (N - 1), d - 1)
    diag = np.zeros(d)
    np.add.at(diag, A, y)  # zbar_A = A as an integer
    np.add.at(diag, (d - 1) ^ A, y)  # z_A
    W = np.diag(diag)
    W[0, d - 1] = W[d - 1, 0] = -1.0
    return W


def weight_distribution(populations: NDArray[np.float64]) -> NDArray[np.float64]:
    """Hamming-weight distribution P[w], shape (N + 1,), from all 2^N string populations (shape (2^N,))."""
    pops = np.asarray(populations, dtype=float)
    N = int(np.log2(len(pops)))
    w = np.array([i.bit_count() for i in range(2**N)])
    return np.bincount(w, weights=pops, minlength=N + 1).astype(np.float64)


def size_costs(P: NDArray[np.float64], form: Form = "sqrt") -> NDArray[np.float64]:
    """g_s for s = 1 .. N // 2, shape (N // 2,), from the weight distribution P (shape (N + 1,)).

    See the module docstring for the two forms.
    """
    P = np.maximum(np.asarray(P, dtype=float), 0.0)
    N = len(P) - 1
    h = N // 2
    s = np.arange(1, h + 1)
    if form == "sqrt":
        g = np.sqrt(P[s] * P[N - s])
    elif form == "linear":
        g = (P[s] + P[N - s]) / 2
    else:
        raise ValueError("form must be 'sqrt' or 'linear'")
    if N % 2 == 0:
        g[h - 1] = P[h] / 2
    return g


def covering_bound(P: NDArray[np.float64], k: int, form: Form = "sqrt") -> tuple[float, NDArray[np.float64]]:
    """V_k(g) = min_y sum_s y_s g_s over symmetric coverings, and the optimal y_s (shape (N // 2,)).

    Every k-producible state with weight distribution P has |rho(0^N, 1^N)| <= V_k. Float LP; the
    returned value is an upper bound on the exact minimum (see ``best_cover``).
    """
    N = len(P) - 1
    return best_cover(N, k, size_costs(P, form))


def witness_value(P: NDArray[np.float64], coherence: float, k: int, form: Form = "sqrt") -> float:
    """V_k(g) - coherence: negative certifies entanglement depth > k.

    P: Hamming-weight distribution, shape (N + 1,). coherence: |rho(0^N, 1^N)| = C/2.
    For noisy GHZ with the linear form this equals Tr(W_y rho)/2 for the optimal y.
    """
    return covering_bound(P, k, form)[0] - coherence


def certified_depth(P: NDArray[np.float64], coherence: float, form: Form = "sqrt") -> int:
    """Largest D such that the data certify entanglement depth >= D (1 if nothing is certified).

    Scans k = N-1, N-2, ... and returns k + 1 for the first k with witness_value < 0 (V_k grows with k).
    """
    N = len(P) - 1
    for k in range(N - 1, 0, -1):
        if witness_value(P, coherence, k, form) < 0:
            return k + 1
    return 1


def certified_depth_from_PC(P: float, C: float, N: int) -> int:
    """Certified depth from two numbers: P = P(0^N) + P(1^N) and C = 2|rho(0^N, 1^N)| (point estimate).

    The data are inconsistent with every k-producible state iff C (2^(m-1) - 1) > 1 - P, with
    m = ceil(N/k) the fewest blocks of an allowed partition (paper, SM "Population P_GHZ and coherence
    only"). "If": the uniform covering y_A = 1/(2^(m-1) - 1) of Hong-Gao-Yan
    (Thm 1) in the linear witness gives C (2^(m-1) - 1) <= 1 - P for every k-producible state, since all
    off-pole strings together carry 1 - P; so the test certifies depth > k. "Only if": otherwise a mixture of the
    phase-averaged block-GHZ state of one m-block partition with a diagonal remainder is k-producible and
    reproduces (P, C). So this is the best possible certificate from these two numbers.
    """
    for k in range(N - 1, 0, -1):
        m = -(-N // k)
        if C * (2 ** (m - 1) - 1) > 1 - P:
            return k + 1
    return 1


def confident_depth_from_PC(
    P: float,
    C: float,
    N: int,
    sigma_C: float,
    sigma_P: float | None = None,
    n_shots: float | None = None,
    z: float = 3.0,
) -> int:
    """Depth certified at z sigma (default one-sided 3 sigma) by the uniform-weight test on P_GHZ and C alone.

    The test of ``certified_depth_from_PC`` with an error bar, as in the paper (SM "Statistics"): depth > k is
    certified if the margin X = C (2^(m-1) - 1) - (1 - P) exceeds z sigma_X, with m = ceil(N/k) and
    sigma_X = [(2^(m-1) - 1)^2 sigma_C^2 + sigma_P^2]^(1/2). Returns the largest certified depth (k + 1 for the
    largest such k; 1 if none).

    P: P_GHZ = P(0^N) + P(1^N); C: parity-oscillation amplitude, C = 2|rho(0^N, 1^N)|; sigma_C, sigma_P: their
    standard errors. Give sigma_P for tabulated values (the published 1 sigma error), or n_shots for a measured
    histogram, which uses the binomial sigma_P = [P (1 - P) / n_shots]^(1/2).
    """
    if sigma_P is not None:
        sP = float(sigma_P)
    elif n_shots is not None:
        sP = float(np.sqrt(P * (1 - P) / n_shots))
    else:
        raise ValueError("give sigma_P or n_shots")
    for k in range(N - 1, 0, -1):
        f = 2 ** (-(-N // k) - 1) - 1
        if C * f - (1 - P) > z * float(np.hypot(f * sigma_C, sP)):
            return k + 1
    return 1
