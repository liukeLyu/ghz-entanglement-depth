"""Quick start: the exact threshold table for N = 4..12, then certified depth from a toy histogram."""

from __future__ import annotations

import numpy as np

from ghzdepth import certified_depth, certified_depth_from_PC, threshold

print("Noise threshold p*_k(N) = 1 - x*_k(N): noisy GHZ is k-producible iff p >= p*")
print("N \\ k " + "".join(f"{k:>9d}" for k in range(1, 12)))
for N in range(4, 13):
    print(f"{N:5d} " + "".join(f"{1 - float(threshold(N, k, exact=True)):9.4f}" for k in range(1, N)))
print("exact, e.g. p*_4(8) =", 1 - threshold(8, 4, exact=True))

# Toy data: a 20-qubit GHZ with fidelity below 1/2. The off-pole population sits on strings
# a few flips away from 0^N or 1^N (bit-flip errors), and the parity oscillation has amplitude C.
N, P_pole, C = 20, 0.40, 0.36
w = np.arange(N + 1)
tail = np.exp(-w / 2.5) + np.exp(-(N - w) / 2.5)
tail[[0, N]] = 0
P = (1 - P_pole) * tail / tail.sum()
P[0] = P[N] = P_pole / 2
print(f"\nToy histogram, N = {N}: fidelity F = (P_pole + C)/2 = {(P_pole + C) / 2:.2f} certifies nothing")
print("certified depth from the full histogram (sqrt form):", certified_depth(P, C / 2))
print("certified depth from P_pole and C only:            ", certified_depth_from_PC(P_pole, C, N))
