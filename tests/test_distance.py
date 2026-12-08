"""Checks of the HS distance to the k-producible set (``ghzdepth.distance``), each against something independent of it.

1. zero iff k-producible: white noise just below / above x*_k (exact LP threshold), and k >= N;
2. closed forms for pure GHZ_N (derived below, not taken from the program);
3. brute force at N = 3, 4, 5: a fully corrective Frank-Wolfe (conditional gradient) on dense density
   matrices, whose linear minimisation oracle is an alternating eigenvector search over products of block pure
   states (all maximal partitions, random restarts). Its iterate is an explicit k-producible state, so its
   distance is an upper bound that must come down to the program's value; the same oracle checks the program's
   witness, Tr(W psi) >= 0 for every k-producible pure psi it finds. Its atoms are twirled (T|psi><psi|, still
   k-producible) so that it converges in a few dozen steps; at N = 3 plain dense atoms are checked too;
4. a non-symmetric state: the twirled distance and its certified lower bound sit below Frank-Wolfe on the
   original state.

Closed forms for rho = |GHZ_N><GHZ_N| (populations 1/2 on 0^N, 1^N; c = 1/2):
* k = N - 1: every biseparable sigma has F = <GHZ|sigma|GHZ> <= 1/2 (it is the k = N - 1 white-noise threshold:
  rho(x) is (N-1)-producible iff x <= (2^(N-1) - 1)/(2^N - 1), i.e. F <= 1/2). With H = |GHZ><GHZ| - I/2^N,
  ||H||^2 = 1 - 2^-N and Tr(H(rho - sigma)) = 1 - F >= 1/2, so D >= (1/2)/sqrt(1 - 2^-N). The white-noise state
  at that threshold is biseparable and at distance (1 - x*) sqrt(1 - 2^-N) = the same. So D^2 = 2^(N-2)/(2^N - 1).
* k = 1: averaging over the global flip X^N (which keeps GHZ and full separability) makes the nearest sigma
  flip-symmetric, so by SM Corollary 1 at k = 1 (only the all-singleton partition, which contains every cut) it is
  separable iff c' <= p_w for every 0 < w < N (and c' <= p_0, which holds below). The M = 2^N - 2 middle strings
  sit at p_w = c' (raising them only costs), the poles at q = (1 - M c')/2, so
  D^2 = min_c' [2 (M c'/2)^2 + M c'^2 + 2 (1/2 - c')^2] = 1/2 - 2/((2^N - 1)^2 + 3), at c' = 2/((2^N - 1)^2 + 3).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np
import pytest
from numpy.typing import NDArray

from ghzdepth import damped_ghz_shells, threshold
from ghzdepth.distance import (
    HSDistance,
    depolarized_ghz_shells,
    hs_distance,
    twirl_shells,
    white_noise_ghz_shells,
)

AGREE = 1e-5  # program vs Frank-Wolfe, relative
CERT = 1e-9  # certified bracket vs exact closed forms, relative
rng = np.random.default_rng(20261208)


# ------------------------------------------------------------------ dense states from shells


def dense_state(P: NDArray[np.float64], c: float) -> NDArray[np.float64]:
    """The permutation-invariant single-coherence X state (P_w, c) as a 2^N x 2^N matrix."""
    N = len(P) - 1
    w = np.array([i.bit_count() for i in range(2**N)])
    nw = np.bincount(w, minlength=N + 1)
    rho = np.diag(P[w] / nw[w])
    rho[0, -1] = rho[-1, 0] = c
    return rho


def ghz_closed_form(N: int, k: int) -> float:
    """D_k(GHZ_N) for k = 1 and k = N - 1 (module docstring)."""
    if k == N - 1:
        return float(np.sqrt(2 ** (N - 2) / (2**N - 1)))
    if k == 1:
        return float(np.sqrt(0.5 - 2 / ((2**N - 1) ** 2 + 3)))
    raise ValueError


# ------------------------------------------------------------------ Frank-Wolfe brute force (dense, from scratch)


def maximal_partitions(N: int, k: int) -> list[list[tuple[int, ...]]]:
    """Set partitions of range(N) into blocks of size <= k in which no two blocks can be merged."""

    def rec(rest: list[int]) -> Iterator[list[tuple[int, ...]]]:
        if not rest:
            yield []
            return
        first, others = rest[0], rest[1:]
        for r in range(min(k, len(rest)) - 1, -1, -1):
            for comb_ in itertools.combinations(others, r):
                block = (first, *comb_)
                left = [x for x in others if x not in comb_]
                for p in rec(left):
                    yield [block, *p]

    out = []
    for p in rec(list(range(N))):
        sizes = sorted(len(b) for b in p)
        if len(sizes) == 1 or sizes[0] + sizes[1] > k:
            out.append(p)
    return out


def product_vector(
    N: int, blocks: list[tuple[int, ...]], states: list[NDArray[np.complex128]]
) -> NDArray[np.complex128]:
    """The product of block states as a vector in site order (site 0 = most significant)."""
    v = np.ones(1, dtype=complex)
    order: list[int] = []
    for b, s in zip(blocks, states, strict=True):
        v = np.kron(v, s)
        order += list(b)
    T = v.reshape([2] * N).transpose(np.argsort(order))
    return np.asarray(T.reshape(-1), dtype=np.complex128)


def lmo(
    G: NDArray[np.complex128], N: int, k: int, starts: int = 8, sweeps: int = 100,
    warm: dict[int, list[list[NDArray[np.complex128]]]] | None = None,
) -> tuple[float, NDArray[np.complex128]]:
    """min <psi|G|psi> over k-producible pure psi (heuristic): alternating block eigenvectors from random starts.

    starts: random starts in all, spread over the maximal partitions (at least 2 each). warm: per partition, block
    states to start from as well; updated in place with the best states found (warm starts across FW steps).
    """
    Gt = G.reshape([2] * (2 * N))
    parts = maximal_partitions(N, k)
    per = max(2, -(-starts // len(parts)))
    best_val, best_psi = np.inf, np.zeros(2**N, dtype=complex)
    for pi, blocks in enumerate(parts):
        Gbs = []  # G with block i's sites first, shape (d_i, d_rest, d_i, d_rest); the rest in block order
        for i, b in enumerate(blocks):
            perm = list(b) + [x for j, o in enumerate(blocks) if j != i for x in o]
            db = 2 ** len(b)
            Gbs.append(Gt.transpose(perm + [N + p for p in perm]).reshape(db, -1, db, 2**N // db))
        inits = [[rng.normal(size=2 ** len(b)) + 1j * rng.normal(size=2 ** len(b)) for b in blocks] for _ in range(per)]
        if warm is not None:
            inits += [list(s) for s in warm.get(pi, [])]
        found: list[tuple[float, list[NDArray[np.complex128]]]] = []
        for states in inits:
            states = [s / np.linalg.norm(s) for s in states]
            val = np.inf
            for _ in range(sweeps):
                for i in range(len(blocks)):
                    phi = np.ones(1, dtype=complex)
                    for j in range(len(blocks)):
                        if j != i:
                            phi = np.outer(phi, states[j]).ravel()
                    M = np.einsum("iajb,a,b->ij", Gbs[i], phi.conj(), phi)
                    ev, evec = np.linalg.eigh((M + M.conj().T) / 2)
                    states[i] = evec[:, 0]
                new = float(ev[0])
                done = val - new < 1e-14 * max(1.0, abs(new))
                val = new
                if done:
                    break
            found.append((val, states))
            if val < best_val:
                best_val, best_psi = val, product_vector(N, blocks, states)
        if warm is not None:
            warm[pi] = [s for _, s in sorted(found, key=lambda f: f[0])[:3]]
    return best_val, best_psi


def twirl(A: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """T(A) for dense A: diagonal averaged over each Hamming weight, plus the (0^N, 1^N) entries; the rest removed.

    This is the average over the local phase gates of SM Lemma 2 and over qubit permutations, written out directly.
    """
    d = A.shape[0]
    N = int(np.log2(d))
    w = np.array([i.bit_count() for i in range(d)])
    diag = np.real(np.diag(A))
    avg = np.bincount(w, weights=diag, minlength=N + 1) / np.bincount(w, minlength=N + 1)
    out = np.diag(avg[w]).astype(complex)
    out[0, -1], out[-1, 0] = A[0, -1], A[-1, 0]
    return out


def frank_wolfe(
    rho: NDArray[np.complex128], N: int, k: int, iters: int, tol: float = 1e-9, twirled: bool = False
) -> float:
    """Fully corrective Frank-Wolfe for min ||rho - sigma||_HS over conv(k-producible pure states): upper bound.

    Each step adds the oracle's atom for the gradient 2 (sigma - rho), then re-optimises the weights of all atoms
    (NNLS with the trace constraint as a heavy row). The iterate is an explicit mixture of k-producible states, so
    its distance is an upper bound on the true one whatever the oracle's quality. twirled (only for T rho = rho):
    each atom |psi><psi| is replaced by T|psi><psi|, still k-producible (a mixture of local-phase and permuted
    copies); the iterate then lives in the N + 2 real dimensions of permutation-invariant single-coherence X
    operators, and the weights converge in far fewer steps.
    """
    d = 2**N
    atoms = [np.eye(d, dtype=complex)[:, [0]] @ np.eye(d, dtype=complex)[[0], :]]  # |0..0><0..0| is a product
    from scipy.optimize import nnls

    def vec(A: NDArray[np.complex128]) -> NDArray[np.float64]:
        return np.concatenate([A.real.ravel(), A.imag.ravel()])

    alpha = np.ones(1)
    sigma = atoms[0]
    best = np.inf
    warm: dict[int, list[list[NDArray[np.complex128]]]] = {}
    for _ in range(iters):
        G = 2 * (sigma - rho)
        _, psi = lmo(G, N, k, warm=warm)
        gap = float(np.real(np.trace(G @ (sigma - np.outer(psi, psi.conj())))))
        atom = np.outer(psi, psi.conj())
        atoms.append(twirl(atom) if twirled else atom)
        A = np.column_stack([vec(a) for a in atoms])
        heavy = 1e6
        A2 = np.vstack([A, heavy * np.ones((1, len(atoms)))])
        b2 = np.concatenate([vec(rho), [heavy]])
        alpha, _ = nnls(A2, b2, maxiter=50 * len(atoms))
        alpha = alpha / alpha.sum()
        keep = alpha > 1e-14
        atoms = [a for a, kp in zip(atoms, keep, strict=True) if kp]
        alpha = alpha[keep]
        sigma = sum(a * w for a, w in zip(atoms, alpha, strict=True))
        best = min(best, float(np.linalg.norm(rho - sigma)))
        if gap < tol:
            break
    return best


def check_witness(r: HSDistance, rho: NDArray[np.float64]) -> float:
    """min <psi|W|psi> over k-producible pure psi found by the oracle (must be >= 0); Tr(W rho) as reported."""
    W = r.witness_matrix()
    assert np.trace(W @ rho) == pytest.approx(r.witness_value, rel=1e-9, abs=1e-12)
    assert 0 < -r.witness_value <= r.lower
    return lmo(W.astype(complex), r.N, r.k, starts=60)[0]


# ------------------------------------------------------------------ 1. zero iff k-producible


@pytest.mark.parametrize("N", [3, 4, 6, 8])
def test_zero_iff_kproducible_white_noise(N: int) -> None:
    for k in range(1, N):
        xs = threshold(N, k)
        below = hs_distance(*white_noise_ghz_shells(N, xs * (1 - 1e-6)), N=N, k=k)
        above = hs_distance(*white_noise_ghz_shells(N, min(1.0, xs * (1 + 1e-3))), N=N, k=k)
        assert below.upper == 0.0
        assert above.lower > 0.0
        assert above.lower <= above.upper
        assert above.distance == pytest.approx(above.upper, rel=1e-5)


def test_k_at_least_N_is_zero() -> None:
    for N in (3, 5):
        P, c = white_noise_ghz_shells(N, 1.0)
        for k in (N, N + 1):
            assert hs_distance(P, c, N, k).upper == 0.0


def test_distance_grows_with_x_and_shrinks_with_k() -> None:
    N = 6
    d = [[hs_distance(*white_noise_ghz_shells(N, x), N=N, k=k).distance for x in (0.6, 0.8, 1.0)] for k in (1, 3, 5)]
    assert all(np.diff(row).min() > 0 for row in d)
    assert all(np.diff(np.array(d)[:, j]).max() < 0 for j in range(3))


# ------------------------------------------------------------------ 2. closed forms for pure GHZ


@pytest.mark.parametrize("N", [2, 3, 4, 6, 8, 10])
def test_pure_ghz_closed_forms(N: int) -> None:
    P, c = white_noise_ghz_shells(N, 1.0)
    for k in sorted({1, N - 1}):
        r = hs_distance(P, c, N, k)
        ref = ghz_closed_form(N, k)
        assert r.lower <= ref * (1 + CERT) and r.upper >= ref * (1 - CERT), (N, k, r, ref)
        assert r.distance == pytest.approx(ref, rel=1e-6)


# ------------------------------------------------------------------ 3. brute force


def cases(N: int) -> list[tuple[str, NDArray[np.float64], float]]:
    """(name, P, c): white noise, local depolarizing, amplitude damping (needs tilts)."""
    logP, logc = damped_ghz_shells(N, 0.25)
    return [
        ("white", *white_noise_ghz_shells(N, 0.8)),
        ("depolarizing", *depolarized_ghz_shells(N, 0.1)),
        ("damping", np.exp(logP), float(np.exp(logc))),
    ]


def brute_force(N: int, k: int, iters: int) -> None:
    for name, P, c in cases(N):
        r = hs_distance(P, c, N, k)
        rho = dense_state(P, c)
        fw = frank_wolfe(rho.astype(complex), N, k, iters, twirled=True)
        print(f"N={N} k={k} {name}: program {r.distance:.10f} [{r.lower:.10f}, {r.upper:.10f}], FW {fw:.10f}, "
              f"rel {(fw - r.distance) / r.distance:.2e}")
        assert r.lower <= fw * (1 + 1e-9), (name, r, fw)  # certified lower bound below an explicit state
        assert fw == pytest.approx(r.distance, rel=AGREE), (name, r.distance, fw)
        assert check_witness(r, rho) >= -1e-9, name


@pytest.mark.parametrize("N,k", [(3, 1), (3, 2), (4, 1), (4, 2), (4, 3)])
def test_brute_force_small(N: int, k: int) -> None:
    brute_force(N, k, iters=150)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_brute_force_N5(k: int) -> None:
    brute_force(5, k, iters=300)


@pytest.mark.parametrize("k", [1, 2])
def test_brute_force_without_twirl_N3(k: int) -> None:
    """Plain dense Frank-Wolfe (no twirled atoms) also comes down to the program: a check of the twirl reduction."""
    N = 3
    for name, P, c in cases(N)[:2]:
        r = hs_distance(P, c, N, k)
        fw = frank_wolfe(dense_state(P, c).astype(complex), N, k, iters=150)
        assert r.lower <= fw * (1 + 1e-9)
        assert fw == pytest.approx(r.distance, rel=AGREE), (name, r.distance, fw)


# ------------------------------------------------------------------ 4. non-symmetric state


def test_twirled_distance_below_frank_wolfe_of_original() -> None:
    N, k = 3, 1
    P, c = depolarized_ghz_shells(N, 0.1)
    X = rng.normal(size=(2**N, 2**N)) + 1j * rng.normal(size=(2**N, 2**N))
    R = X @ X.conj().T
    rho = 0.9 * dense_state(P, c) + 0.1 * R / np.trace(R)
    Pt, ct = twirl_shells(rho)
    r = hs_distance(Pt, ct, N, k)
    fw = frank_wolfe(rho, N, k, iters=100)
    assert r.lower > 0
    assert r.lower <= r.distance * (1 + 1e-9) <= fw * (1 + 1e-6), (r, fw)
