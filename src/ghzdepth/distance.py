"""Hilbert-Schmidt distance to the k-producible set for permutation-invariant single-coherence X states (prototype).

Experimental: not in the paper. rho is a single-coherence X state (diagonal except c = rho(0^N, 1^N)) whose
per-string population p_w depends only on the Hamming weight w; P_w = C(N, w) p_w. We want

    D_k(rho) = min { ||rho - sigma||_HS : sigma k-producible },   ||X||_HS = Tr(X^dag X)^(1/2).

Reduction to a symmetric sigma. Let T be the twirl of SM Lemma 2 (average of U sigma U^dag over the local phase
gates U = diag(1, i^theta_1) x ... x diag(1, i^theta_N) with sum theta = 0 mod 4) followed by the average over
qubit permutations. It keeps the populations and rho(0^N, 1^N) and removes every other off-diagonal entry.
(i) T is a mixture of local unitaries and relabelings, so it maps k-producible states to k-producible states.
(ii) Each term of T preserves ||.||_HS and T is linear, so ||T X|| <= ||X|| (triangle inequality).
(iii) T rho = rho. Hence for every k-producible sigma, T sigma is k-producible and
||rho - T sigma|| = ||T(rho - sigma)|| <= ||rho - sigma||: a nearest state may be taken of the form T sigma, a
permutation-invariant single-coherence X state (Q_w, c'). A phase gate on one qubit moves the phase of c and c'
freely without changing the distance or k-producibility, and |c - c'| >= ||c| - |c'||, so take c, c' real >= 0:

    ||rho - sigma||^2 = sum_w (P_w - Q_w)^2 / C(N, w) + 2 (|c| - c')^2.

(Q, c') is k-producible iff c' <= c_exact(Q), the exponential-cone program of ``ghzdepth.xstate`` (Theorem 2,
SM Corollary 2). So D_k is the optimum of one convex program over (Q, C_lambda, u_lambda = C_lambda s_lambda):

    min || ((P_w - Q_w) / sqrt(C(N, w)))_w , sqrt(2) (|c| - sum_lambda C_lambda) ||_2
    s.t. sum_w Q_w = 1, Q >= 0, sum_lambda C_lambda sum_{j: w(j) = w} a_j exp(<s_lambda, v_j>) <= Q_w (w = 0..N),

an exponential-cone program with one second-order cone, over the same cones (maximal shapes lambda, patterns j)
as ``solve_xstate``. It is solved by an interior-point solver at tight tolerances (status often reads
"optimal_inaccurate"; the certified bracket below does not rely on it).

Certified bracket lower <= D_k <= upper:
  upper (rigorous): the solver point (Q, C, s), Q clipped and renormalised, is re-evaluated in 50-digit
         arithmetic and rescaled into feasibility (``certified_inner``), so a k-producible state with populations
         Q and coherence c_in exists; upper = ||rho - (Q, min(c_in, |c|))||, evaluated in 50 digits.
  lower (rigorous, to the same standard as ``certified_outer``): let H be any operator with diagonal h_w on the
         strings of weight w and -g (g >= 0) at (0^N, 1^N) and (1^N, 0^N). Every lambda >= 0 with m_k(lambda) >= 1
         (certified by weighted AM-GM with exact rational weights, ``witness_constant``) gives
         |sigma(0^N, 1^N)| <= sum_w lambda_w Q_w(sigma) for EVERY k-producible sigma (SM, "Symmetrization").
         So Tr(H sigma) >= sum_w (h_w - 2 g lambda_w) Q_w(sigma) >= b := min_w (h_w - 2 g lambda_w), and by
         Cauchy-Schwarz ||rho - sigma|| >= (b - Tr(H rho)) / ||H||_HS. Candidates: lambda from the program's shell
         duals (also floored and, for flip-symmetric P, symmetrised) and from ``certified_outer`` at the solver
         point; H = sigma_hat - rho for the solver point and for the dual point below.
         The same lambda gives a second bound: the set {Q in the simplex, c' <= lambda.Q} contains every
         (twirled) k-producible state, and the Lagrange dual of the distance to it is explicit (``_dual_value``),
         so any multipliers (mu >= 0, tau) give D_k^2 >= dual value (weak duality). It is maximised in floats
         and evaluated in 50 digits; it is far less sensitive to solver tolerance than the witness, which matters
         near the k-producible boundary, where D_k is small. lower is the best of all of these.
         W = (H - b I) / ||H|| is a witness: Tr(W sigma) >= 0 for every k-producible sigma, Tr(W rho) <= -lower_W
         with lower_W <= lower the best witness bound (``HSDistance.witness_value``).

Both bounds read only P_w and |rho(0^N, 1^N)|. For a general state rho, ``twirl_shells`` gives (P, |c|) of T rho,
and lower(T rho) <= D_k(T rho) <= D_k(rho) (W detects rho itself once a phase gate makes rho(0^N, 1^N) >= 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Any, cast

import mpmath as mp
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.special import xlogy

from .combinatorics import maximal_shapes
from .xstate import (
    XStateSolution,
    certified_inner,
    certified_outer,
    log_binom,
    shape_data,
    solve_shells,
    witness_constant,
    xstate_bounds,
)


@dataclass(frozen=True)
class HSDistance:
    """HS distance from the permutation-invariant single-coherence X state (P_w, c) to the k-producible set.

    distance: solver optimum (accurate to solver tolerance); lower, upper: certified bracket (module docstring).
    Q: shape (N + 1,), shell populations of the nearest symmetric k-producible state found; c_near: its coherence.
    witness_diag: shape (N + 1,), diagonal entry of W on each string of weight w; witness_coh: the entry of W at
    (0^N, 1^N) and (1^N, 0^N). W = (H - b I) / ||H||_HS has Tr(W sigma) >= 0 on k-producible sigma;
    witness_value = Tr(W rho), with -witness_value <= lower <= D_k (lower may also come from the dual bound).
    All zero when rho is certified k-producible. status: how the result was obtained.
    """

    N: int
    k: int
    distance: float
    lower: float
    upper: float
    Q: NDArray[np.float64]
    c_near: float
    witness_diag: NDArray[np.float64]
    witness_coh: float
    witness_value: float
    status: str

    def witness_matrix(self) -> NDArray[np.float64]:
        """Dense W, shape (2^N, 2^N); small N only."""
        w = np.array([i.bit_count() for i in range(2**self.N)])
        W = np.diag(self.witness_diag[w])
        W[0, -1] = W[-1, 0] = self.witness_coh
        return W


# ------------------------------------------------------------------ states


def white_noise_ghz_shells(N: int, x: float) -> tuple[NDArray[np.float64], float]:
    """(P_w, c) of x |GHZ_N><GHZ_N| + (1 - x) I / 2^N."""
    P = np.array([comb(N, w) for w in range(N + 1)], dtype=float) * (1 - x) / 2**N
    P[0] += x / 2
    P[N] += x / 2
    return P, x / 2


def depolarized_ghz_shells(N: int, q: float) -> tuple[NDArray[np.float64], float]:
    """(P_w, c) of GHZ_N under local depolarizing rho -> (1 - q) rho + q Tr(rho) I / 2 on each qubit.

    Per string of weight w: p_w = [(1 - q/2)^(N-w) (q/2)^w + (q/2)^(N-w) (1 - q/2)^w] / 2; c = (1 - q)^N / 2.
    """
    w = np.arange(N + 1)
    a, b = 1 - q / 2, q / 2
    lb = np.array([log_binom(N, v) for v in range(N + 1)])
    P = 0.5 * (np.exp(lb + xlogy(N - w, a) + xlogy(w, b)) + np.exp(lb + xlogy(w, a) + xlogy(N - w, b)))
    return P, (1 - q) ** N / 2


def twirl_shells(rho: NDArray[Any]) -> tuple[NDArray[np.float64], float]:
    """(P_w, |c|) of T rho for a dense state rho (shape (2^N, 2^N)): the input of a lower bound on D_k(rho)."""
    d = rho.shape[0]
    N = int(np.log2(d))
    w = np.array([i.bit_count() for i in range(d)])
    P = np.bincount(w, weights=np.real(np.diag(rho)), minlength=N + 1).astype(np.float64)
    return P, float(abs(rho[0, d - 1]))


# ------------------------------------------------------------------ the program

TIGHT = {  # interior-point tolerances: the lower bound is only as good as the duals
    "CLARABEL": {"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12, "tol_feas": 1e-12, "tol_ktratio": 1e-10, "max_iter": 500},
    "MOSEK": {"mosek_params": {"MSK_DPAR_INTPNT_CO_TOL_REL_GAP": 1e-14, "MSK_DPAR_INTPNT_CO_TOL_PFEAS": 1e-14,
                               "MSK_DPAR_INTPNT_CO_TOL_DFEAS": 1e-14}},
}


def _solve_tight(prob: Any, solver: str) -> str:
    """Solve a cvxpy problem with tight tolerances; raise unless the status is (inaccurate) optimal."""
    from cvxpy.error import SolverError

    try:
        prob.solve(solver=solver, **TIGHT.get(solver, {}))
    except SolverError as e:
        raise RuntimeError(f"{solver} failed: {e}") from e
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"{solver} returned status {prob.status}")
    return f"{solver}:{prob.status}"



def _mp_dist(P: NDArray[np.float64], c: float, Q: NDArray[np.float64], cq: float, N: int) -> float:
    """||(P, c) - (Q, cq)||_HS in 50 digits, rounded up by a relative 1e-14."""
    with mp.workdps(50):
        s = mp.fsum((mp.mpf(float(P[w])) - mp.mpf(float(Q[w]))) ** 2 / comb(N, w) for w in range(N + 1))
        s += 2 * (mp.mpf(c) - mp.mpf(cq)) ** 2
        return float(mp.sqrt(s)) * (1 + 1e-14)


def _solve_distance(
    P: NDArray[np.float64], c: float, N: int, k: int, solver: str
) -> tuple[float, NDArray[np.float64], dict[tuple[int, ...], float], dict[tuple[int, ...], NDArray[np.float64]],
           NDArray[np.float64], str]:
    """The conic program of the module docstring: (value, Q, C_lambda, s_lambda, shell duals, status)."""
    import cvxpy as cp
    from cvxpy.constraints.exponential import ExpCone

    shapes = maximal_shapes(N, k)
    tds = [shape_data(t) for t in shapes]
    rows_t = np.concatenate([np.full(len(td.w), i) for i, td in enumerate(tds)])
    wj = np.concatenate([td.w for td in tds])
    loga = np.concatenate([td.loga for td in tds])
    Au = sp.block_diag([sp.csr_matrix(td.V) for td in tds], format="csr")
    nJ = len(wj)
    Sy = sp.csr_matrix((np.ones(nJ), (np.arange(nJ), rows_t)), shape=(nJ, len(shapes)))
    M = sp.csr_matrix((np.ones(nJ), (wj, np.arange(nJ))), shape=(N + 1, nJ))
    C = cp.Variable(len(shapes), nonneg=True)
    u = cp.Variable(cast(Any, Au).shape[1])
    E = cp.Variable(nJ, nonneg=True)
    Q = cp.Variable(N + 1, nonneg=True)
    shell = cast(Any, M @ E <= Q)
    wt = 1 / np.sqrt(np.array([comb(N, w) for w in range(N + 1)], dtype=float))
    resid = cp.hstack([cp.multiply(wt, P - Q), np.sqrt(2) * (c - cp.sum(C))])
    cons: list[Any] = [ExpCone(Au @ u + cp.multiply(loga, Sy @ C), Sy @ C, E), shell, cp.sum(Q) == 1]
    prob = cp.Problem(cp.Minimize(cp.norm(resid, 2)), cons)
    status = _solve_tight(prob, solver)
    if C.value is None or u.value is None or Q.value is None:
        raise RuntimeError(f"no solution returned: {status}")
    Cv = np.maximum(np.asarray(C.value, float), 0.0)
    uv = np.asarray(u.value, float)
    off = np.cumsum([0] + [len(td.sizes) for td in tds])
    y = {t: float(Cv[i]) for i, t in enumerate(shapes)}
    s = {t: uv[off[i] : off[i + 1]] / max(Cv[i], 1e-300) for i, t in enumerate(shapes)}
    nu = np.maximum(np.asarray(shell.dual_value, float).ravel(), 0.0)
    return float(cast(Any, prob.value)), np.asarray(Q.value, float), y, s, nu, status


def _dual_value(
    mu: float, tau: float, P: NDArray[np.float64], c: float, lam: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64]]:
    """Lagrange dual function of min ||(P, c) - (Q, t)||^2 over {Q >= 0, sum Q = 1, t <= lambda.Q}, and its Q.

    L = sum_w (P_w - Q_w)^2 / C(N, w) + 2 (c - t)^2 + mu (t - lambda.Q) + tau (sum Q - 1); minimised in closed form:
    t = c - mu / 4 and Q_w = max(0, P_w - C(N, w) (tau - mu lambda_w) / 2). Float; see ``_dual_bound`` for 50 digits.
    """
    N = len(P) - 1
    B = np.array([comb(N, w) for w in range(N + 1)], dtype=float)
    a = tau - mu * lam
    Q = np.maximum(0.0, P - B * a / 2)
    return float(np.sum((P - Q) ** 2 / B + a * Q) + mu * c - mu**2 / 8 - tau), Q


def _dual_bound(P: NDArray[np.float64], c: float, lam: NDArray[np.float64]) -> tuple[float, NDArray[np.float64], float]:
    """(sqrt of the best dual value, its primal point Q, t): a rigorous lower bound on the distance to the outer set.

    Any (mu >= 0, tau) gives dist^2 >= dual value (weak duality). tau(mu) solves sum Q(mu, tau) = 1 (Q is
    decreasing in tau), and the concave dual is maximised over mu by bounded Brent; the value at the final
    (mu, tau) is recomputed in 50 digits.
    """
    from scipy.optimize import brentq, minimize_scalar

    N = len(P) - 1
    B = np.array([comb(N, w) for w in range(N + 1)], dtype=float)

    def tau_of(mu: float) -> float:
        hi = float(np.max(mu * lam + 2 * P / B))
        span = 1.0
        while np.maximum(0.0, P - B * (hi - span - mu * lam) / 2).sum() < 1:
            span *= 2
        def excess(t: float) -> float:
            return float(np.maximum(0.0, P - B * (t - mu * lam) / 2).sum() - 1)

        return float(cast(Any, brentq)(excess, hi - span, hi, xtol=1e-300, rtol=1e-15, maxiter=500))

    res = minimize_scalar(lambda m: -_dual_value(m, tau_of(m), P, c, lam)[0], bounds=(0.0, 8 * c), method="bounded",
                          options={"xatol": 1e-15 * c})
    mu = float(cast(Any, res).x)
    tau = tau_of(mu)
    Q = _dual_value(mu, tau, P, c, lam)[1]
    with mp.workdps(50):
        val = mp.mpf(mu) * mp.mpf(c) - mp.mpf(mu) ** 2 / 8 - mp.mpf(tau)
        for w in range(N + 1):
            aw = mp.mpf(tau) - mp.mpf(mu) * mp.mpf(float(lam[w]))
            Bw = mp.mpf(comb(N, w))
            qw = max(mp.mpf(0), mp.mpf(float(P[w])) - Bw * aw / 2)
            val += (mp.mpf(float(P[w])) - qw) ** 2 / Bw + aw * qw
        low = float(mp.sqrt(val)) * (1 - 1e-14) if val > 0 else 0.0
    return low, Q / max(Q.sum(), 1e-300), c - mu / 4


def _lower(
    P: NDArray[np.float64], c: float, N: int, k: int, points: list[tuple[NDArray[np.float64], float]],
    loglam: NDArray[np.float64],
) -> tuple[float, float, NDArray[np.float64], float]:
    """(lower bound, witness lower bound, witness diagonal, witness coherence) for one dual lambda (any scale).

    The lower bound is the best of the dual bound on the outer set {c' <= lambda.Q} and the witnesses
    H = point - (P, c) over the given points and the dual's primal point.
    """
    lm = witness_constant(loglam, N, k)  # rigorous lower bound on log m_k(lambda)
    if not np.isfinite(lm):
        return 0.0, 0.0, np.zeros(N + 1), 0.0
    # lambda as the floats actually used below: m_k >= 1 holds for exp(loglam - lm) up to the AM-GM margin
    lam_f = np.where(np.isfinite(loglam), np.exp(np.minimum(loglam - lm, 700.0)), 0.0)
    low_dual, Qd, td = _dual_bound(P, c, lam_f)
    best = (0.0, np.zeros(N + 1), 0.0)
    with mp.workdps(50):
        B = [mp.mpf(comb(N, w)) for w in range(N + 1)]
        lam = [mp.mpf(float(v)) for v in lam_f]
        for Q, cq in [*points, (Qd, td)]:
            h = [(mp.mpf(float(Q[w])) - mp.mpf(float(P[w]))) / B[w] for w in range(N + 1)]
            g = mp.mpf(c) - mp.mpf(cq)
            nH = mp.sqrt(mp.fsum(B[w] * h[w] ** 2 for w in range(N + 1)) + 2 * g**2)
            if nH == 0 or g < 0:
                continue
            b = min(h[w] - 2 * g * lam[w] for w in range(N + 1))
            trHrho = mp.fsum(h[w] * mp.mpf(float(P[w])) for w in range(N + 1)) - 2 * g * mp.mpf(c)
            low = float((b - trHrho) / nH) * (1 - 1e-14)
            if low > best[0]:
                best = (low, np.array([float((h[w] - b) / nH) for w in range(N + 1)]), float(-g / nH))
    return max(low_dual, best[0]), best[0], best[1], best[2]


def hs_distance(P: NDArray[np.float64], c: float, N: int, k: int, solver: str = "CLARABEL") -> HSDistance:
    """HS distance from the permutation-invariant single-coherence X state (P_w, c) to the k-producible N-qubit states.

    P: shape (N + 1,), shell populations (sum 1); c: rho(0^N, 1^N) (its modulus is used). solver: a cvxpy
    exponential-cone solver ("CLARABEL", "MOSEK"). Returns the solver value with a certified bracket
    [lower, upper], the nearest state found and the witness (module docstring). k >= N, or a state certified
    k-producible by ``xstate_bounds``, gives 0 exactly.
    """
    P = np.asarray(P, dtype=float)
    c = float(abs(c))
    if P.shape != (N + 1,):
        raise ValueError("P must have shape (N + 1,)")
    zero = HSDistance(N, k, 0.0, 0.0, 0.0, P.copy(), c, np.zeros(N + 1), 0.0, 0.0, "k-producible")
    if k >= N or c == 0:
        return zero
    try:
        if xstate_bounds(P, c, k).R_inner >= 1.0:
            return zero
    except RuntimeError:  # no shape fits under P (e.g. pure GHZ): c_exact(P) = 0 < c
        pass
    val, Q, C, s, nu, status = _solve_distance(P, c, N, k, solver)
    Q = np.maximum(Q, 0.0)
    Q = Q / Q.sum()
    cq = sum(C.values())
    if cq <= 0:  # nothing to certify: the diagonal state Q is 1-producible
        d = _mp_dist(P, c, Q, 0.0, N)
        return HSDistance(N, k, val, 0.0, d, Q, 0.0, np.zeros(N + 1), 0.0, 0.0, status)
    # upper: certify the solver point (y = C / cq, tilts s) against the shells Q
    with np.errstate(divide="ignore"):
        logQ = np.log(Q)
    sol = XStateSolution(N, k, logQ, np.arange(N + 1), float(np.log(cq)), False, 1.0,
                         {t: v / cq for t, v in C.items()}, s, np.zeros(N + 1), status)
    c_in = min(cq * certified_inner(sol), c)
    upper = _mp_dist(P, c, Q, c_in, N)
    # lower: duals of the distance program, and certified_outer of the max-coherence program at Q
    # (flip-symmetric P: the optimum is flip-symmetric, so the symmetrised duals and point are candidates too)
    flip = bool(np.allclose(P, P[::-1], rtol=1e-12, atol=0))
    duals = [nu, (nu + nu[::-1]) / 2] if flip else [nu]
    points = [(Q, cq), ((Q + Q[::-1]) / 2, cq)] if flip else [(Q, cq)]
    cands = []
    for mu in duals:
        for floor in (0.0, 1e-12, 1e-8):
            if mu.max() > 0:
                with np.errstate(divide="ignore"):
                    cands.append(np.log(np.maximum(mu, floor * mu.max())))
    try:
        cands.append(certified_outer(solve_shells(logQ, float(np.log(cq)), N, k))[1])
    except RuntimeError:
        pass
    lower, wit = 0.0, (0.0, np.zeros(N + 1), 0.0)
    for ll in cands:
        r = _lower(P, c, N, k, points, ll)
        lower = max(lower, r[0])
        if r[1] > wit[0]:
            wit = r[1:]
    return HSDistance(N, k, val, lower, upper, Q, cq, wit[1], wit[2], -wit[0], status)
