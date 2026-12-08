"""Fig. 2 of the paper: depth certified by four criteria for GHZ_100 under local depolarizing noise of strength q.

Criteria, each as a test "the state is not k-producible" on the coherence c = (1 - q)^N / 2 and the populations
of the noisy state (paper, SM Sec. "Noise models and comparison with other criteria"):
  this work      c > V_k = min over symmetric coverings of sum_s ybar_s g_s, g_s = sqrt(P_s P_{N-s})
                 (ghzdepth.covering_bound; exact for this flip-symmetric state, SM Corollary 1);
  Hong-Gao-Yan   uniform weights: c (2^(m-1) - 1) > (1 - P_0 - P_N) / 2, m = ceil(N/k);
  QFI            F_Q[rho, J_z] = 4 N^2 c^2 / (p_0 + p_N) > s k^2 + r^2, N = s k + r;
  fidelity       F = (p_0 + p_N)/2 + c > 1/2, which certifies only k = N - 1.
For each criterion and k, the threshold q*_k (the test holds for q < q*_k) is found by a 60-point grid on [0, 1]
followed by bisection to 1e-9. The certified depth at q is 1 + max{k : q < q*_k}.

Run:  python paper/fig2_criteria.py [workers]     (about 1.5 min on 4 cores)
Writes paper/output/depolarizing_N100.csv (columns N, k, ours, hgy, qfi, fid: thresholds q*_k) and
paper/output/fig2_criteria.pdf.
"""

from __future__ import annotations

import csv
import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from common import OUT, depolarized_ghz, out_path, read_csv  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from ghzdepth import covering_bound  # noqa: E402

N = 100
CRIT = [  # column, label, colour, linestyle, width
    ("ours", "this work", "#1b4f9c", "-", 1.6),
    ("hgy", "Hong–Gao–Yan", "#e6550d", "-.", 1.1),
    ("qfi", "QFI", "#756bb1", ":", 1.4),
    ("fid", "GHZ fidelity", "#636363", "--", 1.0),
]


def qfi_bound(n: int, k: int) -> int:
    """Largest QFI of a k-producible state for J_z: s k^2 + r^2 with n = s k + r (Hyllus 2012; Toth 2012)."""
    s, r = divmod(n, k)
    return s * k * k + r * r


def detects(crit: str, n: int, k: int, q: float) -> bool:
    """True if `crit` certifies that depolarized GHZ_n at strength q is not k-producible."""
    c, p, P = depolarized_ghz(n, q)
    if crit == "ours":
        return c > covering_bound(P, k, "sqrt")[0]
    if crit == "hgy":
        m = -(-n // k)
        return c > (1 - P[0] - P[n]) / 2 / (2 ** (m - 1) - 1)
    if crit == "qfi":
        return 4 * n * n * c * c / (p[0] + p[n]) > qfi_bound(n, k)
    if crit == "fid":
        return k == n - 1 and (p[0] + p[n] - 1) / 2 + c > 0
    raise ValueError(crit)


def threshold(pred: Callable[[float], bool], qmax: float = 1.0, grid: int = 60, tol: float = 1e-9) -> float:
    """sup{q in [0, qmax] : pred(q)} for a predicate that holds on [0, q*): grid scan, then bisection.

    Returns the last q found to satisfy pred (0 if pred fails at the first grid point).
    """
    qs = np.linspace(0, qmax, grid + 1)[1:-1]
    vals = np.array([pred(q) for q in qs])
    if not vals.any():
        lo, hi = 0.0, float(qs[0])
    elif vals.all():
        lo, hi = float(qs[-1]), qmax
    else:
        last = int(np.where(vals)[0][-1])
        lo, hi = float(qs[last]), float(qs[last + 1]) if last + 1 < len(qs) else qmax
        assert vals[: last + 1].all(), "predicate not monotone on the grid"
    if lo > 0 and not pred(lo):
        return lo
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if pred(mid):
            lo = mid
        else:
            hi = mid
    return lo


def thresh(task: tuple[str, int]) -> tuple[str, int, float]:
    """(criterion, k, q*_k) at N = 100."""
    crit, k = task
    if crit == "fid" and k != N - 1:
        return crit, k, 0.0
    return crit, k, threshold(lambda q: detects(crit, N, k, q))


def depth_curve(th: NDArray[np.float64], q: NDArray[np.float64]) -> NDArray[np.int64]:
    """Certified depth 1 + max{k : q < q*_k}; th[k-1] = q*_k."""
    D = np.ones(len(q), dtype=np.int64)
    for k, t in enumerate(th, start=1):
        D = np.where(q < t, np.maximum(D, k + 1), D)
    return D


def compute(workers: int) -> None:
    """Write paper/output/depolarizing_N100.csv."""
    tasks = [(c, k) for c, *_ in CRIT for k in range(1, N)]
    with ProcessPoolExecutor(workers) as ex:
        res = {(c, k): q for c, k, q in ex.map(thresh, tasks, chunksize=1)}
    with open(out_path("depolarizing_N100.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "k", *(c for c, *_ in CRIT)])
        for k in range(1, N):
            w.writerow([N, k, *(f"{res[(c, k)]:.10g}" for c, *_ in CRIT)])


def plot() -> None:
    """Fig. 2 from paper/output/depolarizing_N100.csv."""
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, a = plt.subplots(figsize=(3.4, 2.3))
    R = read_csv(OUT / "depolarizing_N100.csv")
    n = int(R[0]["N"])
    q = np.linspace(0, 0.45, 6001)
    for col, lab, c, ls, lw in CRIT:
        th = np.array([float(r[col]) for r in R])
        a.step(q, depth_curve(th, q), where="post", color=c, ls=ls, lw=lw, label=lab)
    a.set_xlim(0, 0.45)
    a.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    a.set_ylim(0, n + 3)
    a.set_xlabel("local depolarizing strength $q$")
    a.set_ylabel("certified depth $D$")
    a.legend(loc="upper right", frameon=False, handlelength=2.4, title=f"$N = {n}$", title_fontsize=7.5)
    fig.tight_layout(pad=0.3)
    out = out_path("fig2_criteria.pdf")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    compute(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    plot()
