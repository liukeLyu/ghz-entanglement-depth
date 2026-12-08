"""Paths and small helpers shared by the scripts that reproduce the paper's figures, tables and numbers."""

from __future__ import annotations

import csv
import json
from fractions import Fraction
from math import lgamma, log2
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

PAPER = Path(__file__).resolve().parent
DATA = PAPER / "data"
OUT = PAPER / "output"
BIGCATS = PAPER.parent / "tests" / "data" / "bigcats_kingston_N100_raw.json"


def out_path(name: str) -> Path:
    """Path of an output file in paper/output/ (created if missing)."""
    OUT.mkdir(exist_ok=True)
    return OUT / name


def read_csv(path: Path) -> list[dict[str, str]]:
    """Rows of a CSV file, skipping comment lines that start with '#'."""
    with open(path) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def load_json(path: Path) -> Any:
    """Parsed JSON file."""
    with open(path) as f:
        return json.load(f)


def u_star(N: int, Y: Fraction) -> float:
    """u = -(1/N) log2 x* with x* = 2Y/(2^N + 2Y): the threshold GHZ weight on the exponential scale of Fig. 1."""
    return -(log2(2 * Y) - log2(2**N + 2 * Y)) / N


def depolarized_ghz(N: int, q: float) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """GHZ_N under local depolarizing noise rho -> (1 - q) rho + q Tr(rho) I/2 on each qubit (paper, SM "Noisy states").

    Returns (c, p, P): the coherence c = |rho(0^N, 1^N)| = (1 - q)^N / 2, the per-string population p[w] of a
    string of Hamming weight w, and the weight distribution P[w] = C(N, w) p[w] (shapes (N + 1,)). The binomials
    are taken in log space so that N = 100 does not overflow.
    """
    w = np.arange(N + 1)
    a, b = 1 - q / 2, q / 2
    p = 0.5 * (a ** (N - w) * b**w + b ** (N - w) * a**w)
    logbin = np.array([lgamma(N + 1) - lgamma(v + 1) - lgamma(N - v + 1) for v in range(N + 1)])
    return (1 - q) ** N / 2, p, np.exp(logbin) * p
