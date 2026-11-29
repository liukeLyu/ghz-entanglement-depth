"""Exact rational certificate for the symmetric covering LP (revised simplex in ``fractions.Fraction``).

Primal: max sum_j B_j  s.t. sum_j B_j a_j <= Ns (componentwise), B >= 0, with a_j the integer cut
counts of shape j. Dual: min Ns . y  s.t. a_j . y >= 1 for all j, y >= 0. At optimality the basis
gives both; ``verify_certificate`` re-checks them from scratch.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path


def exact_covering_lp(
    counts: list[list[int]], Ns: list[int], warm: list[int] | None = None
) -> tuple[Fraction, list[Fraction], dict[int, Fraction]]:
    """Exact optimum (Y, y, B) of the covering LP; B lists only nonzero shape weights.

    counts[j][i] = n_lambda_j(s = i + 1); Ns[i] = number of cuts of size i + 1. ``warm`` lists
    shape indices to try entering first (e.g. the float primal support), which saves pivots.
    Dantzig pricing, switching to Bland's rule after a run of degenerate pivots, so it terminates.
    """
    P, S = len(counts), len(Ns)
    basis = [P + i for i in range(S)]  # variable v < P: shape v; v >= P: slack of size v - P
    Binv = [[Fraction(int(i == j)) for j in range(S)] for i in range(S)]
    xB = [Fraction(v) for v in Ns]

    def column(v: int) -> list[Fraction]:
        return [Fraction(int(i == v - P)) for i in range(S)] if v >= P else [Fraction(a) for a in counts[v]]

    def duals() -> list[Fraction]:  # y = c_B^T B^-1 with c = 1 on shapes, 0 on slacks
        rows = [r for r in range(S) if basis[r] < P]
        return [sum((Binv[r][c] for r in rows), Fraction(0)) for c in range(S)]

    def reduced_cost(v: int, y: list[Fraction]) -> Fraction:
        return -y[v - P] if v >= P else 1 - sum((y[i] * a for i, a in enumerate(counts[v]) if a), Fraction(0))

    def step(enter: int) -> bool:
        """Pivot ``enter`` into the basis; returns whether the pivot was degenerate."""
        nonlocal xB
        a = column(enter)
        d = [sum((Binv[r][c] * a[c] for c in range(S) if a[c]), Fraction(0)) for r in range(S)]
        cand = [(xB[r] / d[r], basis[r], r) for r in range(S) if d[r] > 0]
        if not cand:
            raise RuntimeError("unbounded LP (cannot happen for a covering LP)")
        theta, _, r = min(cand)
        xB = [theta if i == r else xB[i] - theta * d[i] for i in range(S)]
        row = [v / d[r] for v in Binv[r]]
        for i in range(S):
            if i != r and d[i]:
                Binv[i] = [u - d[i] * w for u, w in zip(Binv[i], row, strict=True)]
        Binv[r] = row
        basis[r] = enter
        return theta == 0

    for j in warm or []:  # crash: plain ratio test keeps primal feasibility
        if j not in basis and reduced_cost(j, duals()) > 0:
            step(j)

    degenerate = 0
    while True:
        y = duals()
        inb = set(basis)
        rc = [(reduced_cost(v, y), v) for v in range(P + S) if v not in inb]
        pos = [(c, v) for c, v in rc if c > 0]
        if not pos:
            break
        enter = min(v for _, v in pos) if degenerate > 50 else max(pos)[1]
        degenerate = degenerate + 1 if step(enter) else 0

    y = duals()
    B = {basis[r]: xB[r] for r in range(S) if basis[r] < P and xB[r] != 0}
    Y = sum(B.values(), Fraction(0))
    verify_certificate(counts, Ns, y, B, Y)
    return Y, y, B


def verify_certificate(
    counts: list[list[int]], Ns: list[int], y: list[Fraction], B: dict[int, Fraction], Y: Fraction
) -> None:
    """Raise AssertionError unless y is dual feasible, B primal feasible, and both have objective Y (exact)."""
    S = len(Ns)
    if any(v < 0 for v in y) or any(v < 0 for v in B.values()):
        raise AssertionError("negative weight")
    for j, a in enumerate(counts):
        if sum(y[i] * a[i] for i in range(S)) < 1:
            raise AssertionError(f"shape {j} not covered")
    for i in range(S):
        if sum(counts[j][i] * v for j, v in B.items()) > Ns[i]:
            raise AssertionError(f"size {i + 1} overpacked")
    if not sum(Ns[i] * y[i] for i in range(S)) == Y == sum(B.values()):
        raise AssertionError("primal and dual objectives differ")


def soplex_covering_lp(
    counts: list[list[int]], Ns: list[int] | list[Fraction]
) -> tuple[Fraction, list[Fraction], dict[int, Fraction]]:
    """Same as ``exact_covering_lp``, solved by SoPlex in exact rational mode (``soplex`` on PATH).

    SoPlex (https://soplex.zib.de) solves in floating point and repairs the basis by iterative
    refinement in GMP rationals, so it returns the exact optimum much faster than a pure rational
    simplex. Costs are written as exact fractions p/q (scaling them to integers can push them past
    SoPlex's infinity, 1e100); the result is re-checked by ``verify_certificate``. With costs spread
    over more than ~100 orders of magnitude SoPlex's float stage can give up; this raises
    RuntimeError (never a wrong value), and ``exact_cover`` then uses ``exact_covering_lp``.
    """
    import shutil
    import subprocess
    import tempfile

    exe = shutil.which("soplex")
    if exe is None:
        raise FileNotFoundError("soplex not on PATH (brew install soplex)")
    rhs = [Fraction(v) for v in Ns]
    S = len(rhs)
    lines = ["Maximize", " obj: " + " + ".join(f"b{j}" for j in range(len(counts))), "Subject To"]
    for i in range(S):
        terms = [f"{a[i]} b{j}" for j, a in enumerate(counts) if a[i]]
        if terms:
            lines.append(f" c{i}: " + "\n + ".join(terms) + f" <= {rhs[i]}")
    lines.append("End")
    with tempfile.TemporaryDirectory() as d:
        lp = Path(d) / "cover.lp"
        lp.write_text("\n".join(lines) + "\n")
        xs, ys = Path(d) / "x.sol", Path(d) / "y.sol"
        out = subprocess.run(
            [exe, "--readmode=1", "--solvemode=2", "-f0", "-o0", f"-X={xs}", f"-Y={ys}", str(lp)],
            capture_output=True, text=True, check=False,
        )
        if "problem is solved [optimal]" not in out.stdout:
            raise RuntimeError("SoPlex did not report an optimal solution:\n" + out.stdout[-2000:])
        B = _read_sol(xs, "b")
        yd = _read_sol(ys, "c")
    Bd = {j: v for j, v in B.items() if v != 0}
    y = [yd.get(i, Fraction(0)) for i in range(S)]
    Y = sum(Bd.values(), Fraction(0))
    verify_certificate(counts, Ns, y, Bd, Y)  # type: ignore[arg-type]
    return Y, y, Bd


def _read_sol(path: Path, prefix: str) -> dict[int, Fraction]:
    """Parse a SoPlex rational solution file: lines 'name value' with value an integer or p/q."""
    vals: dict[int, Fraction] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].startswith(prefix) and parts[0][len(prefix) :].isdigit():
            vals[int(parts[0][len(prefix) :])] = Fraction(parts[1])
    return vals
