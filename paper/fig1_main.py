"""Fig. 1 of the paper: exact entanglement depth of white-noise GHZ states.

(a) Depth D against the noise strength p for N = 4, 6, 8, 12. (b) D/N against u = -(1/N) log2 x for
N = 12, 24, 36, 48, 60, with the proved N -> infinity staircase D/N -> 1/m on e(m) <= u < e(m+1),
e(m) = 1 - H(1/m) (H: binary entropy in bits).
Data: exact Y*(N, k) from paper/output/ystar_table.csv (made by ystar_table.py; computed here if missing).

Run:  python paper/fig1_main.py        (a few seconds)
Writes paper/output/fig_main.pdf.
"""

from __future__ import annotations

from fractions import Fraction
from math import log2

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from common import OUT, out_path, read_csv, u_star  # noqa: E402
from ystar_table import FIG1_N, make_table  # noqa: E402


def H(q: float) -> float:
    """Binary entropy in bits."""
    return 0.0 if q <= 0 or q >= 1 else -q * log2(q) - (1 - q) * log2(1 - q)


def e(m: int) -> float:
    """Asymptotic threshold exponent for at least m blocks: x* ~ 2^{-N e(m)}."""
    return 1 - H(1 / m)


def load() -> dict[int, dict[int, Fraction]]:
    """N -> {k: Y*(N, k)} for the Fig. 1 sizes, from paper/output/ystar_table.csv or computed afresh."""
    T: dict[int, dict[int, Fraction]] = {}
    if (OUT / "ystar_table.csv").exists():
        for r in read_csv(OUT / "ystar_table.csv"):
            T.setdefault(int(r["N"]), {})[int(r["k"])] = Fraction(r["Y_star"])
    if not all(N in T and len(T[N]) == N - 1 for N in FIG1_N):
        T = {}
        for (N, k), Y in make_table(FIG1_N).items():
            T.setdefault(N, {})[k] = Y
    return T


def depth_steps(us: list[float], n: int) -> tuple[list[float], list[float]]:
    """Vertices of depth against u, from large u (depth 1) down to u = 0 (depth N); us[k-1] = u*_k."""
    xs, ys = [60.0], [1.0]  # u = 60 is p = 1 to plotting accuracy
    for k in range(1, n):
        xs += [us[k - 1], us[k - 1]]
        ys += [k, k + 1]
    xs.append(0.0)
    ys.append(n)
    return xs, ys


def main() -> None:
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7})
    T = load()
    cmap = plt.get_cmap("viridis")
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True)

    # (a) depth against p, linear
    small = [4, 6, 8, 12]
    for i, n in enumerate(small):
        us = [u_star(n, T[n][k]) for k in range(1, n)]
        xs, ys = depth_steps(us, n)
        p = [1 - 2 ** (-n * u) for u in xs]  # GHZ weight x = 2^{-N u}, p = 1 - x
        axa.plot(p, ys, color=cmap(i / (len(small) - 1) * 0.9), lw=1.4, label=f"$N = {n}$")
    axa.axvline(0.5, color="0.6", ls=":", lw=0.8)
    axa.set_xlim(0, 1)
    axa.set_ylim(0.5, 12.5)
    axa.set_yticks([1, 2, 4, 6, 8, 10, 12])
    axa.set_xlabel(r"noise strength $p$")
    axa.set_ylabel("entanglement depth $D$")
    axa.text(-0.02, 1.02, "(a)", transform=axa.transAxes, va="bottom", ha="right", fontweight="bold")
    axa.legend(frameon=False, loc="upper right")

    # (b) collapse
    large = [12, 24, 36, 48, 60]
    for i, n in enumerate(large):
        us = [u_star(n, T[n][k]) for k in range(1, n)]
        xs, ys = depth_steps(us, n)
        axb.plot(xs, np.array(ys) / n, color=cmap(i / (len(large) - 1) * 0.9), lw=1.1, label=f"$N = {n}$")
    xs, ys = [0.0, 0.0], [1.0, 0.5]
    for m in range(2, 400):
        xs += [e(m + 1), e(m + 1)]
        ys += [1 / m, 1 / (m + 1)]
    axb.plot(xs, ys, color="k", lw=0.9, ls="--", label=r"$N\to\infty$")
    axb.set_xlim(0, 1)
    axb.set_ylim(0, 1.03)
    axb.set_xlabel(r"$u = -\frac{1}{N}\log_2 x$")
    top = axb.secondary_xaxis("top", functions=(lambda u: u, lambda u: u))  # labels only
    xt = [1e-3, 1e-6, 1e-12, 1e-18]
    top.set_xticks([-np.log2(v) / 60 for v in xt])
    top.set_xticklabels([rf"$10^{{{round(np.log10(v))}}}$" for v in xt])
    top.set_xlabel(r"GHZ weight $x$ at $N=60$", labelpad=2)
    axb.set_ylabel("$D/N$")
    axb.text(-0.02, 1.02, "(b)", transform=axb.transAxes, va="bottom", ha="right", fontweight="bold")
    axb.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.16, 1.0))

    out = out_path("fig_main.pdf")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
