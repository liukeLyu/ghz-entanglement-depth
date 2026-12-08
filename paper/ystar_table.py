"""Exact Y*(N, k) for every k, the data behind Fig. 1 and the thresholds x*_k(N) = 2Y*/(2^N + 2Y*).

Paper item: Fig. 1 (N = 4, 6, 8, 12, 24, 36, 48, 60) and SM "Exact values" (every k at every N <= 62). Each
value is certified by ghzdepth.symmetric_lp(exact=True): a rational covering and a rational packing with equal
objectives. The script also checks every value against tests/data/ystar_sample.csv, the 203 values of an
independent exact solver over all shapes.

Run:  python paper/ystar_table.py          # Fig. 1 sizes, about 2 s
      python paper/ystar_table.py --all    # N = 3..62, every k, about 10 s
Writes paper/output/ystar_table.csv (columns N, k, Y_star as an exact fraction).
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

from common import PAPER, out_path, read_csv

from ghzdepth import symmetric_lp

FIG1_N = (4, 6, 8, 12, 24, 36, 48, 60)


def row(task: tuple[int, int]) -> tuple[int, int, Fraction]:
    """(N, k, Y*) from the exact symmetric LP."""
    N, k = task
    Y = symmetric_lp(N, k, exact=True).Y
    assert isinstance(Y, Fraction)
    return N, k, Y


def make_table(Ns: tuple[int, ...] | range, workers: int = 4) -> dict[tuple[int, int], Fraction]:
    """{(N, k): Y*} for every k = 1 .. N - 1 at each N."""
    tasks = [(N, k) for N in Ns for k in range(1, N)]
    with ProcessPoolExecutor(workers) as ex:
        return {(N, k): Y for N, k, Y in ex.map(row, tasks, chunksize=8)}


def check_sample(T: dict[tuple[int, int], Fraction]) -> int:
    """Compare with the independent reference values in tests/data/ystar_sample.csv; returns the number checked."""
    ref = read_csv(PAPER.parent / "tests" / "data" / "ystar_sample.csv")
    n = 0
    for r in ref:
        key = (int(r["N"]), int(r["k"]))
        if key in T:
            assert T[key] == Fraction(r["Y_star"]), (key, T[key], r["Y_star"])
            n += 1
    return n


def main() -> None:
    Ns = range(3, 63) if "--all" in sys.argv else FIG1_N
    T = make_table(Ns)
    path = out_path("ystar_table.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "k", "Y_star"])
        for (N, k), Y in sorted(T.items()):
            w.writerow([N, k, str(Y)])
    print(f"wrote {path}: {len(T)} values; {check_sample(T)} equal to the independent reference sample")


if __name__ == "__main__":
    main()
