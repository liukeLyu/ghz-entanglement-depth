"""Derive the NQUIRE inputs of Table I and the SM table of all rows from the downloaded NQUIRE data release.

Source: S. Hernández López, U. Aseginolaza and G. Valverde, Cross-Platform Benchmarking Data (Zenodo, 2026),
doi:10.5281/zenodo.23340620 (file ghz-benchmarking.zip, 219 MB, licence CC BY 4.0), described in
S. Hernández et al., arXiv:2611.14114. Download it first, e.g.
    curl -L -o ghz-benchmarking.zip https://zenodo.org/records/23340620/files/ghz-benchmarking.zip

Used runs: the six IBM runs with protocol.method == "population_coherence" (ibm_miami, ibm_pittsburgh and
ibm_torino; normalized_results/<run>.json). Each GHZ size N has N + 1 settings of m shots each. Setting 0 is the
Z basis and gives the Hamming-weight histogram. Setting j = 1..N measures M_j = prod_q (cos t_j X_q + sin t_j Y_q),
t_j = j pi / N, as the parity of all N bits. On this grid only the frequency-N part of <M_t> survives the
alternating sum, so

    C = (1/N) sum_j (-1)^j M_j = 2 Re[e^{i phi0} rho(0^N, 1^N)] <= 2 |rho(0^N, 1^N)|,

a conservative estimate of the coherence, with standard error sigma_C = sqrt(sum_j (1 - M_j^2) / m) / N
(independent settings). No readout mitigation and no measurement twirling.

Run:  python paper/extract_nquire.py PATH/TO/ghz-benchmarking.zip      (a few seconds; the zip is read in place)
Writes paper/data/nquire_ibm.json (per run and N: shots m, Hamming-weight counts, P_GHZ, C, sigma_C).
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA

PROVENANCE = (
    "Derived from the NQUIRE GHZ benchmark data release: S. Hernandez Lopez, U. Aseginolaza, G. Valverde, "
    "Cross-Platform Benchmarking Data, Zenodo (2026), doi:10.5281/zenodo.23340620, file ghz-benchmarking.zip "
    "(md5 cd9ed5a32cdadf88a6fe01a0bd885ac6), described in S. Hernandez et al., arXiv:2611.14114. Licence of the "
    "release: CC BY 4.0 (redistribution with attribution allowed). Derived numbers only (Hamming-weight counts of "
    "the Z setting, parity estimate C and its error), made by paper/extract_nquire.py."
)


def parity_mean(counts: dict[str, int]) -> float:
    """<prod_q Z_q> of the readout bits: mean of (-1)^(number of ones)."""
    tot = sum(counts.values())
    return sum(((-1) ** b.count("1")) * c for b, c in counts.items()) / tot


def summarise(entry: dict[str, Any]) -> dict[str, Any]:
    """Shots m, Hamming-weight counts, P_GHZ, C and sigma_C of one GHZ size of one run."""
    n = int(entry["n_qubits"])
    mc = entry["measurement_counts"]
    assert len(mc) == n + 1, (n, len(mc))
    shots = {sum(d.values()) for d in mc}
    assert len(shots) == 1, shots
    m = shots.pop()
    z = mc[0]
    cw = np.zeros(n + 1, dtype=np.int64)
    for b, c in z.items():
        assert len(b) == n and set(b) <= {"0", "1"}
        cw[b.count("1")] += c
    M = np.array([parity_mean(mc[j]) for j in range(1, n + 1)])
    C = float(np.mean((-1.0) ** np.arange(1, n + 1) * M))
    return {"N": n, "shots": m, "counts_w": cw.tolist(), "P_GHZ": int(cw[0] + cw[n]) / m, "C": C,
            "sigma_C": float(np.sqrt(np.sum(1 - M**2) / m) / n)}


def main(zip_path: str) -> None:
    runs = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if "/normalized_results/" not in name or not name.endswith(".json"):
                continue
            r = json.loads(zf.read(name))
            if r["metadata"].get("provider") != "IBM" or r["protocol"]["method"] != "population_coherence":
                continue
            run = Path(name).stem
            runs.append({"run": run, "device": run.rsplit("_", 2)[0], "sizes": [summarise(e) for e in r["results"]]})
    out = DATA / "nquire_ibm.json"
    with open(out, "w") as f:
        json.dump({"provenance": PROVENANCE, "runs": runs}, f, indent=1)
    print(f"wrote {out}: {len(runs)} runs, {sum(len(r['sizes']) for r in runs)} sizes")


if __name__ == "__main__":
    main(sys.argv[1])
