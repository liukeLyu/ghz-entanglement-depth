"""Table I and the SM table of all rows: entanglement depth certified from raw public GHZ data with F <= 1/2.

Both columns are certified at one-sided 3 sigma from the same data:
  Uniform     the uniform cut weights of Hong-Gao-Yan, which read only P_GHZ = P_0 + P_N and C
              (ghzdepth.confident_depth_from_PC; binomial sigma_P for histograms, published sigma_P otherwise);
  This work   the exact single-coherence X-state program on the Hamming-weight histogram, Eq. (exp_program),
              over a simultaneous confidence region (ghzdepth.confident_xstate_depth). Where only (P_GHZ, C)
              are tabulated, the optimal test is the uniform one, so both columns agree.
Data (all shipped): IBM 2025 (Big cats, N = 100) tests/data/bigcats_kingston_N100_raw.json; NQUIRE 2026
paper/data/nquire_ibm.json (from extract_nquire.py); Monz 2011 and Omran 2019 paper/data/published_PC.csv.
Table I keeps, for each NQUIRE device, the size with F <= 1/2 where this work certifies most (ties to larger N).

Run:  python paper/tables.py [workers]      (about 1 min on 4 cores; the N = 100 row takes most of it)
Writes paper/output/table_experiment.tex (Table I) and paper/output/table_experiment_sm.tex (the SM table of all rows).
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from common import BIGCATS, DATA, load_json, out_path, read_csv  # noqa: E402

from ghzdepth import confident_depth_from_PC, confident_xstate_depth  # noqa: E402

Row = tuple[str, int, float, str, int, int]  # (experiment, N, F, data, uniform 3-sigma depth, our 3-sigma depth)
NAMES = {"Monz2011": "Monz et al. (2011)", "Omran2019": "Omran et al. (2019)"}
HIST = "histogram"


def histogram_row(task: tuple[str, list[float], float, float]) -> Row:
    """Row for Hamming-weight counts (shape (N + 1,)), C and sigma_C."""
    label, counts_list, C, sigma_C = task
    counts = np.asarray(counts_list, dtype=float)
    N, m = len(counts) - 1, float(counts.sum())
    P = (counts[0] + counts[N]) / m
    uniform = confident_depth_from_PC(P, C, N, sigma_C, n_shots=m)
    ours = confident_xstate_depth(counts, C, sigma_C).depth
    return label, N, (P + C) / 2, HIST, uniform, ours


def histogram_tasks() -> list[tuple[str, list[float], float, float]]:
    """IBM 2025 and every NQUIRE (run, N) with F <= 1/2."""
    bc = load_json(BIGCATS)
    tasks = [("IBM (2025)", list(np.array(bc["P_weight"]) * bc["n_eff"]), bc["C"], bc["sigma_C"])]
    for r in load_json(DATA / "nquire_ibm.json")["runs"]:
        t = r["run"][-15:]  # run timestamp YYYYMMDD_HHMMSS
        label = f"IBM {r['device'][4:].capitalize()} ({t[4:6]}/{t[6:8]} {t[9:11]}:{t[11:13]})"
        for s in r["sizes"]:
            if (s["P_GHZ"] + s["C"]) / 2 <= 0.5:
                tasks.append((label, s["counts_w"], s["C"], s["sigma_C"]))
    return tasks


def tabulated_rows() -> list[Row]:
    """Rows of published_PC.csv with N >= 4 and F <= 1/2; both columns are the uniform-weight test."""
    out: list[Row] = []
    for r in read_csv(DATA / "published_PC.csv"):
        N, P, C = int(r["N"]), float(r["P"]), float(r["C"])
        if N >= 4 and (P + C) / 2 <= 0.5:
            D = confident_depth_from_PC(P, C, N, float(r["sigma_C"]), sigma_P=float(r["sigma_P"]))
            out.append((NAMES[r["experiment"]], N, (P + C) / 2, r"$P_{\rm GHZ}$, $C$", D, D))
    return out


def best_per_device(rows: list[Row]) -> list[Row]:
    """One row per device: largest 3-sigma depth of this work, ties to the larger N; sorted by decreasing N."""
    best: dict[str, Row] = {}
    for r in rows:
        dev = r[0].split(" (")[0]
        if dev not in best or (r[5], r[1]) > (best[dev][5], best[dev][1]):
            best[dev] = (f"{dev} (2026)",) + r[1:]
    return sorted(best.values(), key=lambda t: -t[1])


def write_tex(name: str, rows: list[Row], with_data: bool) -> None:
    """Write paper/output/<name>.tex in the layout of the manuscript's tables."""
    cols = ["Experiment", "$N$", "$F$"] + (["Data"] if with_data else []) + ["Uniform", "This work"]
    tex = [r"\begin{tabular}{l" + "c" * (len(cols) - 1) + "}", r"\hline\hline", " & ".join(cols) + r" \\", r"\hline"]
    for exp, n, F, data, uni, D in rows:
        cells = [exp.replace("_", r"\_"), str(n), f"{F:.2f}"] + ([data] if with_data else []) + [str(uni), str(D)]
        tex.append(" & ".join(cells) + r" \\")
    tex += [r"\hline\hline", r"\end{tabular}"]
    path = out_path(f"{name}.tex")
    path.write_text("\n".join(tex) + "\n")
    print("wrote", path)
    print("\n".join(tex[4:-2]))


def main(workers: int) -> None:
    with ProcessPoolExecutor(workers) as ex:
        hist = list(ex.map(histogram_row, histogram_tasks(), chunksize=1))
    ibm, nq = hist[:1], hist[1:]
    pub = tabulated_rows()
    write_tex("table_experiment", ibm + best_per_device(nq), with_data=False)
    sm = ibm + sorted(nq, key=lambda t: (t[0], -t[1])) + sorted(pub, key=lambda t: (t[0], -t[1]))
    write_tex("table_experiment_sm", sm, with_data=True)
    print(f"NQUIRE: this work certifies more than uniform weights at {sum(r[5] > r[4] for r in nq)} of {len(nq)} sizes")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
