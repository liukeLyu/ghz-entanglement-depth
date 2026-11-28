"""Certified depth from published data: IBM ibm_kingston 100-qubit GHZ, raw counts (Big cats, arXiv:2510.09520)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ghzdepth import certified_depth, certified_depth_from_PC, confident_depth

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
