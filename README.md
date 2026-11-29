# ghzdepth

Code for *Exact Entanglement Depth of Noisy GHZ States* (L. Lyu). It computes, for every N and k, the exact white-noise threshold at which an N-qubit GHZ state

$$\rho(x) = x\,|\mathrm{GHZ}_N\rangle\langle\mathrm{GHZ}_N| + (1-x)\,\frac{I}{2^N}$$

stops being k-producible, and it applies the matching witness to measured data: a Hamming-weight histogram and the GHZ coherence. The threshold is the optimum of a **linear program**, not a semidefinite program, so it is solved exactly in rational arithmetic.

## Quick start

```python
from ghzdepth import threshold, certified_depth

threshold(8, 4, exact=True)  # Fraction(63, 191): rho(x) is 4-producible iff x <= 63/191
1 - threshold(8, 4, exact=True)  # the noise threshold p* = 128/191

# Data: P[w] = probability of Hamming weight w (w = 0..N), C = parity-oscillation amplitude
certified_depth(P, C / 2)  # e.g. 34 for IBM's raw 100-qubit GHZ at fidelity 0.07
```

`python examples/quickstart.py` prints the threshold table for N = 4–12 and certifies depth from a toy histogram whose fidelity is below 1/2. At such a fidelity the fidelity criterion certifies nothing. The histogram certifies depth 18 of 20, while the two numbers P(0^N) + P(1^N) and C alone certify 10.

## What it computes

**The LP.** A cut A | Aᶜ *belongs to* a partition π if A is a union of whole blocks of π. A partition is allowed if it has at least two blocks, each of size at most k. Then ρ(x) is k-producible iff x ≤ x\*ₖ(N) = 2Y\*/(2^N + 2Y\*), where

$$Y^* = \max_{\beta\ge0}\Big\{\sum_\pi\beta_\pi : \sum_{\pi\ni A}\beta_\pi\le1\ \forall A\Big\} = \min_{y\ge0}\Big\{\sum_A y_A : \sum_{A\in\pi}y_A\ge1\ \forall\pi\Big\}.$$

The dual y gives the witness and the primal β gives an explicit k-producible decomposition at the threshold.

| Function | What it does | Arithmetic |
|---|---|---|
| `full_lp(N, k)` | (P) and (D) over all 2^(N−1) − 1 cuts and all allowed set partitions; returns Y\*, y per cut, β per partition | float (HiGHS); N ≤ 10 (Bell-number many partitions; `maximal_only=True` reaches N = 11–12 for small k) |
| `symmetric_lp(N, k, exact=False)` | the same LP reduced by site permutations to cut sizes s and maximal partition shapes λ; returns Y\*, y_s, B_λ | float, or `exact=True`: rational primal and dual, checked feasible with equal objectives in exact arithmetic (`fractions`); tested to N = 70 |
| `threshold(N, k, exact=False)` | x\*ₖ(N) = 2Y\*/(2^N + 2Y\*); p\* = 1 − x\* | as above |
| `witness_operator(N, y)` | dense W_y = Σ_A y_A(\|z_A⟩⟨z_A\| + \|z̄_A⟩⟨z̄_A\|) − (\|0^N⟩⟨1^N\| + h.c.); Tr(W_y σ) ≥ 0 on k-producible σ | float, small N |
| `decomposition(N, k, x, exact=False)` | ρ(x) = Σ_π q_π τ_π + D at x ≤ x\*, with τ_π a phase-averaged product of block GHZ states and D ≥ 0 diagonal; `.matrix()` rebuilds ρ | exact or float; N ≤ 10 |
| `witness_value(P, c, k, form)` | V_k − c; negative certifies depth > k from a weight distribution P and c = \|ρ(0^N, 1^N)\| = C/2 | float LP (upper bound on V_k) |
| `certified_depth(P, c, form="sqrt")` | largest D with depth ≥ D certified | float |
| `certified_depth_from_PC(P, C, N)` | the best certificate from P = P(0^N) + P(1^N) and C alone | closed form |
| `confident_depth(counts, C, sigma_C)` | `certified_depth` at one-sided 3σ: simultaneous Clopper–Pearson bounds on the populations, Gaussian bound on C, Bonferroni | float |

**Why maximal shapes suffice.** A coarser partition owns a subset of the cuts of any refinement. So y covers every allowed partition iff it covers the maximal ones, in which no two blocks can be merged (the two smallest blocks sum to more than k). There are at most a few hundred maximal shapes for N ≤ 62.

**The witness on data (rigorous, no assumption on the state).** Every k-producible σ satisfies |σ(0^N, 1^N)| ≤ Σ_A y_A √(σ(z_A) σ(z̄_A)) for any covering y. Here z_A is 0 on A and 1 on Aᶜ, and z̄_A is its bit flip. The linear form, with (σ(z_A) + σ(z̄_A))/2, follows by AM–GM. For a symmetric covering (y_A = y_s for every cut of smaller side s), the strings z_A, z̄_A of the cuts of size s < N/2 run once over all strings of weights s and N − s. Cauchy–Schwarz then bounds the sum by y_s √(P_s P_{N−s}), and AM–GM bounds it by y_{N/2} P_{N/2}/2 at s = N/2. Any state, symmetric or not, with |ρ(0^N, 1^N)| above min_y Σ_s y_s g_s therefore has depth > k. On noisy GHZ the test is exact: it detects ρ(x) at depth > k exactly when x > x\*ₖ(N).

**Solver.** Y\* is always solved exactly, by cutting planes over partition shapes with an exact rational LP on the active shapes. If the `soplex` binary is on PATH (`brew install soplex`; [SoPlex](https://soplex.zib.de) in exact rational mode), it is used; otherwise a built-in rational simplex. The hardest k takes about 2 s at N = 200 and 100 s at N = 300 with SoPlex.

**Conventions.** Site 0 is the most significant bit (`np.kron` order). The Hamming weight is the number of 1s. A cut is stored as its side containing site 0, and its index is `mask − 2^(N−1)`.

## Tests

```bash
pip install -e ".[dev]"
pytest              # a few seconds
pytest -m slow      # adds the 3σ certificate of the IBM data (about 5 s)
```

The tests check the following:
- the thresholds 3/11, 5/21, 5/13 and 63/191, and the closed forms at k = 1, 1/(2^(N−1) + 1) (Dür–Cirac), and at k = N − 1, (2^(N−1) − 1)/(2^N − 1) (fidelity 1/2), for N ≤ 20;
- the full LP against the symmetric LP for every k at N ≤ 8;
- exact Y\* against 204 entries (N up to 70) of a table from an independent exact solver that uses all shapes, not only the maximal ones;
- Tr(W_y ρ) = 2Y(1 − x)/2^N − x, and W_y ≥ 0 on random product states;
- the exact decomposition at x\*, which rebuilds ρ with D ≥ 0 for N = 4–6;
- τ_π against a literal phase average;
- the IBM raw-data certificates: depth ≥ 34 (point) and ≥ 29 (3σ), and 17 from P and C only;
- the solver itself (`tests/test_solver.py`): coverage counts built three independent ways; the exact y covering every shape, not only maximal ones; SoPlex, the rational simplex and HiGHS agreeing on random instances with costs over up to 150 orders of magnitude; exact scaling by 10^±80; the fallbacks when SoPlex is missing or fails and when HiGHS returns a wrong answer; Y\* non-decreasing in k and inside the analytic bounds of the large-N law; the closed forms up to N = 200; and the float path against exact Y\* for every k at N = 60–120.

**Test data.** `tests/data/bigcats_kingston_N100_raw.json` holds the raw (unmitigated, not post-selected) Hamming-weight distribution and parity amplitude of the 100-qubit GHZ on `ibm_kingston`. They were derived from the data of Javadi-Abhari et al., [github.com/ajavadia/big-cats](https://github.com/ajavadia/big-cats) (Apache License 2.0), and the file records its provenance.

## References

* W. Dür and J. I. Cirac, *Classification of multi-qubit mixed states: separability and distillability properties*, [arXiv:quant-ph/9911044](https://arxiv.org/abs/quant-ph/9911044); [Phys. Rev. A 61, 042314 (2000)](https://doi.org/10.1103/PhysRevA.61.042314).
* O. Gühne, G. Tóth and H. J. Briegel, *Multipartite entanglement in spin chains*, [arXiv:quant-ph/0502160](https://arxiv.org/abs/quant-ph/0502160); [New J. Phys. 7, 229 (2005)](https://doi.org/10.1088/1367-2630/7/1/229).
* Y. Hong, T. Gao and F. Yan, *Detection of k-partite entanglement and k-nonseparability of multipartite quantum states*, [arXiv:2012.02987](https://arxiv.org/abs/2012.02987); [Phys. Lett. A 401, 127347 (2021)](https://doi.org/10.1016/j.physleta.2021.127347).
* A. Javadi-Abhari et al., *Big cats: entanglement in 120 qubits and beyond*, [arXiv:2510.09520](https://arxiv.org/abs/2510.09520).
