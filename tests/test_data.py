"""Certified depth from published data.

IBM ibm_kingston 100-qubit GHZ, raw counts (Big cats, arXiv:2510.09520), and the tabulated (P_GHZ, C) of
Monz et al. 2011 (arXiv:1009.6126, Table I, raw) and Omran et al. 2019 (arXiv:1905.05721, Table S1, raw).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ghzdepth import certified_depth, certified_depth_from_PC, confident_depth, confident_depth_from_PC

DATA = json.loads((Path(__file__).parent / "data" / "bigcats_kingston_N100_raw.json").read_text())


def test_ibm_raw_point_estimate() -> None:
    P = np.array(DATA["P_weight"])
    assert certified_depth(P, DATA["C"] / 2) == 34
    assert certified_depth(P, DATA["C"] / 2, "linear") <= 34
    assert certified_depth_from_PC(DATA["P_pole"], DATA["C"], DATA["n"]) == 17


@pytest.mark.slow
def test_ibm_raw_three_sigma() -> None:
    counts = np.array(DATA["P_weight"]) * DATA["n_eff"]
    assert confident_depth(counts, DATA["C"], DATA["sigma_C"]).depth == 29


def test_ibm_raw_uniform_three_sigma() -> None:
    """Uniform weights at 3 sigma with the binomial sigma_P: 17, equal to the point value (paper, SM "Statistics")."""
    D = confident_depth_from_PC(DATA["P_pole"], DATA["C"], DATA["n"], DATA["sigma_C"], n_shots=DATA["n_eff"])
    assert D == 17


@pytest.mark.parametrize(
    ("N", "P", "sigma_P", "C", "sigma_C", "depth"),
    [
        (12, 0.533, 0.009, 0.416, 0.010, 6),  # Monz et al. 2011, trapped ions
        (20, 0.585, 0.014, 0.211, 0.011, 10),  # Omran et al. 2019, Rydberg atoms
        (16, 0.629, 0.012, 0.282, 0.011, 8),
    ],
)
def test_tabulated_PC_three_sigma(N: int, P: float, sigma_P: float, C: float, sigma_C: float, depth: int) -> None:
    """The (P_GHZ, C)-only rows of the paper's SM table, from the published 1 sigma errors."""
    assert confident_depth_from_PC(P, C, N, sigma_C, sigma_P=sigma_P) == depth
    assert confident_depth_from_PC(P, C, N, sigma_C, sigma_P=sigma_P) <= certified_depth_from_PC(P, C, N)
