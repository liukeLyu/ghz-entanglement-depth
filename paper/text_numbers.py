"""Numbers quoted in the paper's main text for white noise and local depolarizing noise, recomputed with ghzdepth.

  Theorem 1 example:  Y*(4, 2) = 3, x*_2(4) = 3/11; uniform weights y = 1 certify D > 2 only for x > 7/15.
  Law:                at N = 100, D >= 50 for every x > x*_49(100) = 6.41e-4; first staircase edge 1 - H(1/3).
  Comparison, local depolarizing noise at N = 100 and q = 0.1: coherence (1 - q)^100 / 2 = 1.3e-5; the covering
                      witness certifies D >= 84 (the exact depth, SM Corollary 1), uniform weights D >= 7, and the
                      QFI and the fidelity certify nothing.
  Comparison, white noise at N = 100: the GHZ weight x needed to certify D > 25 is 0.5 for fidelity, 0.25 for
                      the QFI, 0.125 for uniform weights and 9.6e-8 for the covering witness (x*_25(100)).
  Experiment, IBM 100 qubits raw (Big cats): F = 0.067(1) from the counts; at the point estimate Eq. (exp_program)
                      certifies D >= 34, and a 34-producible state reproduces P_w and C (R_inner >= 1). The 3 sigma
                      values (29, and 17 for uniform weights) are in Table I (tables.py).

Run:  python paper/text_numbers.py      (about 40 s, mostly the IBM point estimate)
Prints each number and writes paper/output/text_numbers.json.
"""

from __future__ import annotations

import json
from fractions import Fraction
from math import log2, sqrt

import numpy as np
from common import BIGCATS, depolarized_ghz, load_json, out_path
from fig2_criteria import detects, qfi_bound

from ghzdepth import certified_depth, symmetric_lp, threshold, xstate_depth


def certified(crit: str, N: int, q: float) -> int:
    """Depth certified by `crit` (see fig2_criteria.detects) at depolarizing strength q: k + 1 for the largest k."""
    return next((k + 1 for k in range(N - 1, 0, -1) if detects(crit, N, k, q)), 1)


def white_qfi_x(N: int, k: int) -> float:
    """Smallest GHZ weight x with F_Q = N^2 x^2 / (x + 2^(1-N)(1 - x)) > s k^2 + r^2 (root of a quadratic)."""
    B = qfi_bound(N, k)
    e = 2.0 ** (1 - N)
    return (B * (1 - e) + sqrt(B * B * (1 - e) ** 2 + 4 * N * N * B * e)) / (2 * N * N)


def main() -> None:
    out: dict[str, object] = {}
    out["Y*(4,2)"] = str(symmetric_lp(4, 2, exact=True).Y)
    out["x*_2(4)"] = str(threshold(4, 2, exact=True))
    out["uniform x for D>2 at N=4 (Y=7)"] = str(Fraction(2 * 7, 2**4 + 2 * 7))
    out["x*_49(100)"] = float(threshold(100, 49, exact=True))
    out["1 - H(1/3)"] = 1 + (1 / 3) * log2(1 / 3) + (2 / 3) * log2(2 / 3)

    N, q = 100, 0.1
    c, p, P = depolarized_ghz(N, q)
    out["depolarizing q=0.1: coherence c"] = c
    out["depolarizing q=0.1: covering witness D"] = certified("ours", N, q)
    out["depolarizing q=0.1: covering witness D (certified_depth)"] = certified_depth(P, c)
    out["depolarizing q=0.1: uniform weights D"] = certified("hgy", N, q)
    out["depolarizing q=0.1: QFI D"] = certified("qfi", N, q)
    out["depolarizing q=0.1: fidelity D"] = certified("fid", N, q)

    k = 25
    m = -(-N // k)
    Y_uniform = Fraction(2 ** (N - 1) - 1, 2 ** (m - 1) - 1)
    out["white N=100, D>25: fidelity x"] = float(Fraction(2 ** (N - 1) - 1, 2**N - 1))
    out["white N=100, D>25: QFI x"] = white_qfi_x(N, k)
    out["white N=100, D>25: uniform weights x"] = float(2 * Y_uniform / (2**N + 2 * Y_uniform))
    out["white N=100, D>25: covering witness x"] = float(threshold(N, k, exact=True))

    bc = load_json(BIGCATS)
    P_GHZ, C, n = bc["P_pole"], bc["C"], bc["n_eff"]
    out["IBM raw N=100: F"] = (P_GHZ + C) / 2
    out["IBM raw N=100: sigma_F"] = 0.5 * float(np.hypot(bc["sigma_C"], sqrt(P_GHZ * (1 - P_GHZ) / n)))
    r = xstate_depth(np.array(bc["P_weight"]), C)
    out["IBM raw N=100: point-estimate depth, Eq. (exp_program)"] = r.depth
    out["IBM raw N=100: R_inner at that depth (>= 1: reproduced by a D-producible state)"] = r.R_inner_at_D

    for key, v in out.items():
        print(f"{key:80s} {v}")
    path = out_path("text_numbers.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
