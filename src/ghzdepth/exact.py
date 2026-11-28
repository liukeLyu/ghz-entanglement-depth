"""Exact rational certificate for the symmetric covering LP (revised simplex in ``fractions.Fraction``).

Primal: max sum_j B_j  s.t. sum_j B_j a_j <= Ns (componentwise), B >= 0, with a_j the integer cut
counts of shape j. Dual: min Ns . y  s.t. a_j . y >= 1 for all j, y >= 0. At optimality the basis
gives both; ``verify_certificate`` re-checks them from scratch.
"""

from __future__ import annotations

from fractions import Fraction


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
