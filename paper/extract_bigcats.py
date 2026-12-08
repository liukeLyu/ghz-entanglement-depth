"""Derive the IBM 100-qubit input of Table I (tests/data/bigcats_kingston_N100_raw.json) from the Big cats data.

Source: A. Javadi-Abhari, S. Martiel, A. Seif, M. Takita and K. X. Wei, Big cats: entanglement in 120 qubits and
beyond, arXiv:2510.09520; data at github.com/ajavadia/big-cats (Apache License 2.0). Download the two files first:
    B=https://raw.githubusercontent.com/ajavadia/big-cats/main
    curl -L -o pop.pkl    $B/data_population/250526_ibm_kingston_ghz100_depth19_coverage52.pkl
    curl -L -o parity.pkl $B/data_parity/250525_ibm_kingston_ghz100_depth19_coverage52_twirls30.pkl

Raw scenario only: no readout mitigation and no post-selection (paritycheck = False, mitigated = False in the
source's fetch_population.py and plot_parity.py). Populations: Hamming-weight histogram of the population
experiment (40 000 shots). Coherence C = 2|rho(0^N, 1^N)|: amplitude of the frequency-N component of the parity
scan, by the Fourier projection on cos(N phi) and sin(N phi) over its 202 equally spaced angles on [0, 2 pi),
which is exact since every other frequency present is orthogonal to these on this grid; its standard error
propagates the per-angle errors of plot_parity.py linearly.

Run:  python paper/extract_bigcats.py DOWNLOAD_DIR       (a few seconds)
Writes paper/output/bigcats_kingston_N100_raw.json; compare it with tests/data/bigcats_kingston_N100_raw.json.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np
import safe_pickle
from common import BIGCATS, out_path


def coherence(q: dict[str, Any]) -> tuple[float, float]:
    """C = 2|rho(0^N, 1^N)| and its standard error from the raw parity scan."""
    n = q["n"]
    angles = np.asarray(q["angles"])
    shots = q["shots"]
    ev = np.asarray(q["main_expvals"][(False, False)], float)  # (angles, twirls)
    ps = np.asarray(q["main_psrs"][(False, False)], float)
    mean = ev.mean(axis=1)
    surv = shots * ps.mean(axis=1)
    nt = ev.shape[1]
    err = np.sqrt((1 / nt) * ((surv - 1) / surv * ev.var(axis=1) + (1 - mean**2) / surv))
    M = len(angles)
    cs, sn = np.cos(n * angles), np.sin(n * angles)
    a, b = 2 / M * np.sum(cs * mean), 2 / M * np.sum(sn * mean)
    amp = float(np.hypot(a, b))
    va, vb = (2 / M) ** 2 * np.sum(cs**2 * err**2), (2 / M) ** 2 * np.sum(sn**2 * err**2)
    return amp, float(np.sqrt((a / amp) ** 2 * va + (b / amp) ** 2 * vb))


def main(dl: str) -> None:
    pop = safe_pickle.load(os.path.join(dl, "pop.pkl"))
    par = safe_pickle.load(os.path.join(dl, "parity.pkl"))
    n = pop["n"]
    hist = np.zeros(n + 1)
    for b, v in pop["probs"][(False, False, False)].items():
        hist[b.count("1")] += float(v)
    hist = np.maximum(hist, 0) / hist.sum()
    C, sC = coherence(par)
    eb = float(pop["ebs"][(False, False, False)])
    with open(BIGCATS) as f:
        shipped = json.load(f)
    out = {"provenance": shipped["provenance"], "n": n, "backend": pop["backend"], "shots_population": pop["shots"],
           "P_weight": hist.tolist(), "P_pole": float(hist[0] + hist[n]), "n_eff": 1 / eb**2, "C": C, "sigma_C": sC}
    path = out_path("bigcats_kingston_N100_raw.json")
    path.write_text(json.dumps(out, indent=1))
    keys = ("P_weight", "P_pole", "n_eff", "C", "sigma_C")
    same = all(np.allclose(out[k], shipped[k], rtol=1e-12, atol=0) for k in keys)
    print(f"wrote {path}; P_GHZ = {out['P_pole']:.4f}, C = {C:.4f} +- {sC:.4f}; equal to the shipped file: {same}")


if __name__ == "__main__":
    main(sys.argv[1])
