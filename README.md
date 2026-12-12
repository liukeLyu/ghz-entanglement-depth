# ghzdepth

Code for *Exact Entanglement Depth of Noisy GHZ States* (L. Lyu, [arXiv:2612.13849](https://arxiv.org/abs/2612.13849)). It computes, for every N and k, the exact white-noise threshold at which an N-qubit GHZ state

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

$$Y^* = \max_{\beta\ge0}\Bigl\lbrace \sum_\pi\beta_\pi : \sum_{\pi\ni A}\beta_\pi\le1\ \forall A\Bigr\rbrace = \min_{y\ge0}\Bigl\lbrace \sum_A y_A : \sum_{A\in\pi}y_A\ge1\ \forall\pi\Bigr\rbrace.$$

The dual y gives the witness and the primal β gives an explicit k-producible decomposition at the threshold.

| Function | What it does | Arithmetic |
|---|---|---|
| `full_lp(N, k)` | (P) and (D) over all 2^(N−1) − 1 cuts and all allowed set partitions; returns Y\*, y per cut, β per partition | float (HiGHS); N ≤ 10 (Bell-number many partitions; `maximal_only=True` reaches N = 11–12 for small k) |
| `symmetric_lp(N, k, exact=False)` | the same LP reduced by site permutations to cut sizes s and maximal partition shapes λ; returns Y\*, ȳ_s, β̄_λ | float, or `exact=True`: rational primal and dual, checked feasible with equal objectives in exact arithmetic (`fractions`); tested to N = 200 |
| `threshold(N, k, exact=False)` | x\*ₖ(N) = 2Y\*/(2^N + 2Y\*); p\* = 1 − x\* | as above |
| `witness_operator(N, y)` | dense W_y = Σ_A y_A(\|z_A⟩⟨z_A\| + \|z̄_A⟩⟨z̄_A\|) − (\|0^N⟩⟨1^N\| + h.c.); Tr(W_y σ) ≥ 0 on k-producible σ | float, small N |
| `decomposition(N, k, x, exact=False)` | ρ(x) = Σ_π q_π τ_π + D at x ≤ x\*, with τ_π a phase-averaged product of block GHZ states and D ≥ 0 diagonal; `.matrix()` rebuilds ρ | exact or float; N ≤ 10 |
| `witness_value(P, c, k, form)` | V_k − c; negative certifies depth > k from a weight distribution P and c = \|ρ(0^N, 1^N)\| = C/2 | float LP (upper bound on V_k) |
| `certified_depth(P, c, form="sqrt")` | largest D with depth ≥ D certified | float |
| `certified_depth_from_PC(P, C, N)` | the best certificate from P = P(0^N) + P(1^N) and C alone | closed form |
| `confident_depth_from_PC(P, C, N, sigma_C, sigma_P or n_shots)` | the same test (uniform weights of Hong–Gao–Yan) at one-sided 3σ: margin C(2^(m−1) − 1) − (1 − P) above 3σ, with binomial σ_P from `n_shots` for a histogram | closed form |
| `confident_depth(counts, C, sigma_C)` | `certified_depth` at one-sided 3σ: simultaneous Clopper–Pearson bounds on the populations, Gaussian bound on C, Bonferroni | float |

**Why maximal shapes suffice.** The cuts of a coarser partition are a subset of the cuts of any refinement. So y covers every allowed partition iff it covers the maximal ones, in which no two blocks can be merged (the two smallest blocks sum to more than k). There are at most a few hundred maximal shapes for N ≤ 62.

**The witness on data (rigorous, no assumption on the state).** Every k-producible σ satisfies |σ(0^N, 1^N)| ≤ Σ_A y_A √(σ(z_A) σ(z̄_A)) for any covering y. Here z_A is 0 on A and 1 on Aᶜ, and z̄_A is its bit flip. The linear form, with (σ(z_A) + σ(z̄_A))/2, follows by AM–GM. For a symmetric covering (y_A = y_s for every cut of smaller side s), the strings z_A, z̄_A of the cuts of size s < N/2 run once over all strings of weights s and N − s. Cauchy–Schwarz then bounds the sum by y_s √(P_s P_{N−s}), and AM–GM bounds it by y_{N/2} P_{N/2}/2 at s = N/2. Any state, symmetric or not, with |ρ(0^N, 1^N)| above min_y Σ_s y_s g_s therefore has depth > k. On noisy GHZ the test is exact: it detects ρ(x) at depth > k exactly when x > x\*ₖ(N).

**Solver.** Y\* is always solved exactly, by cutting planes over partition shapes with an exact rational LP on the active shapes. If the `soplex` binary is on PATH (`brew install soplex`; [SoPlex](https://soplex.zib.de) in exact rational mode), it is used; otherwise a built-in rational simplex. With SoPlex the hardest k takes about 0.1 s at N = 100, 3 s at N = 200 and 2 min at N = 300.

**Single-coherence X states (`ghzdepth.xstate`).** A single-coherence X state is diagonal in the Z basis except for the GHZ coherence c = ρ(0^N, 1^N):

$$\rho = \sum_z p(z)\,|z\rangle\langle z| + c\,|0^N\rangle\langle 1^N| + c^*\,|1^N\rangle\langle 0^N|.$$

Local depolarizing, dephasing and amplitude-damping noise take the GHZ state to such a state. A general X state may also carry the other anti-diagonal entries ρ(z, z̄); those are not covered. A local Z rotation removes the phase of c, so take c ≥ 0. The state is k-producible iff c ≤ c_exact, the optimum of an exponential-cone program over partitions and one "tilt" per block (paper, Theorem 2). When the populations depend only on the Hamming weight, as under identical local noise, it reduces to one constraint per weight and one block of variables per maximal shape, small enough for N in the hundreds. Averaging over qubit relabelings and local Z rotations turns any measured state into such a state without changing P_w, C or k-producibility, so `xstate_depth(P, C)` certifies depth from a Hamming-weight histogram for any state, and `confident_xstate_depth(counts, C, sigma_C)` does so at one-sided 3σ over a simultaneous confidence region (the same statistics as `confident_depth`, with the poles included). On the IBM raw data they give D ≥ 34 and ≥ 29, and at the point estimate a 34-producible state reproduces P_w and C, so no criterion reading only these numbers certifies more. `damping_threshold(N, k)` finds the exact amplitude-damping threshold γ\*ₖ(N) by certified bisection (0.497 at N = 100, k = 25, against 0.350 for coverings without tilts, `damping_threshold_sqrt`). The default solver is open source: column generation, with HiGHS (from SciPy) solving an LP over a growing set of tilts and Newton's method pricing new tilts. `solver="CLARABEL"` or `solver="MOSEK"` (if installed) solve the conic program through cvxpy instead; CLARABEL stalls on several of the large programs. Every reported value is certified independently of the solver: the primal point is re-evaluated in 50-digit arithmetic (inner bound), and the dual witness is bounded by weighted AM–GM (outer bound). A failed solve or an undecided verdict raises.

| Function | What it does |
|---|---|
| `xstate_bounds(P, c, k)` | certified bracket R_inner ≤ c_exact/c ≤ R_outer for the permutation-symmetric single-coherence X state (P_w, c) |
| `xstate_depth(P, C)` | depth certified at the point estimate by the exact witness, and whether it is the most (P_w, C) allow |
| `confident_xstate_depth(counts, C, sigma_C)` | the same at one-sided 3σ |
| `damped_ghz_verdict(N, k, γ)`, `damping_threshold(N, k)` | amplitude-damped GHZ: certified verdict at one γ, and the exact threshold γ\*ₖ(N) |

**Conventions.** Site 0 is the most significant bit (`np.kron` order). The Hamming weight is the number of 1s. A cut is stored as its side containing site 0, and its index is `mask − 2^(N−1)`.

## Distance to the k-producible set (experimental prototype)

Not in the paper. `hs_distance(P, c, N, k)` gives the exact Hilbert–Schmidt distance from a permutation-invariant single-coherence X state (P_w, c) to the set of k-producible states:

```python
from ghzdepth import hs_distance, depolarized_ghz_shells

r = hs_distance(*depolarized_ghz_shells(4, 0.1), N=4, k=2)
r.distance, r.lower, r.upper  # 0.28767834825, certified bracket [0.28767834825, 0.28767834826]
r.Q, r.c_near                 # nearest 2-producible state: Q = (0.319, 0, 0.363, 0, 0.319), c' = 0.181
```

The twirl of SM Lemma 2 followed by qubit permutations maps k-producible states to k-producible states and never increases the distance. So a nearest state can be taken as a permutation-invariant single-coherence X state (Q_w, c'), at squared distance Σ_w (P_w − Q_w)²/C(N, w) + 2(|c| − c')². Its k-producibility is the exponential-cone program of Corollary 2. The distance is then one convex program, an exponential-cone program with one second-order cone. Both ends of the bracket are certified independently of the solver. `upper` is the distance to an explicit k-producible state, checked in 50-digit arithmetic. `lower` comes from a witness W (`r.witness_diag`, `r.witness_coh`, `r.witness_matrix()` for small N): Tr(Wσ) ≥ 0 holds for every k-producible σ, by the AM–GM certificate of the dual, and Tr(Wρ) = `r.witness_value` ≤ 0. The certified `lower` is the best of this witness and of the explicit Lagrange dual of the distance to the outer set that the same dual multipliers define. A state certified k-producible returns 0. For a general state ρ, `twirl_shells(rho)` gives (P_w, |c|) of the twirled state, whose distance is a lower bound on that of ρ. `white_noise_ghz_shells(N, x)` and `depolarized_ghz_shells(N, q)` build the noisy GHZ inputs. `tests/test_distance.py` checks the result against exact closed forms for pure GHZ at k = 1 and k = N − 1. It also checks it against a from-scratch Frank–Wolfe on dense density matrices at N = 3–5. Tested up to N = 50 (a few seconds); at N = 100, k = 25 CLARABEL and MOSEK both fail on this program.

## Tests

```bash
pip install -e ".[dev]"
pytest              # about a minute
pytest -m slow      # adds large N, the IBM data through the single-coherence X-state program and γ*_25(100) (about 12 min)
```

The tests check the following:
- the thresholds 3/11, 5/21, 5/13 and 63/191, and the closed forms at k = 1, 1/(2^(N−1) + 1) (Dür–Cirac), and at k = N − 1, (2^(N−1) − 1)/(2^N − 1) (fidelity 1/2), for N ≤ 20;
- the full LP against the symmetric LP for every k at N ≤ 8;
- exact Y\* against 203 entries (N = 9–62) of a table from an independent exact solver that uses all shapes, not only the maximal ones;
- Tr(W_y ρ) = 2Y(1 − x)/2^N − x, and W_y ≥ 0 on random product states;
- the exact decomposition at x\*, which rebuilds ρ with D ≥ 0 for N = 4–6;
- τ_π against a literal phase average;
- the IBM raw-data certificates: depth ≥ 34 (point) and ≥ 29 (3σ), and 17 from P and C only, also at 3σ; the 3σ uniform-weight test on tabulated (P_GHZ, C): 6 for trapped ions at N = 12, and 10 and 8 for Rydberg atoms at N = 20 and 16;
- the solver itself (`tests/test_solver.py`): coverage counts built three independent ways; the exact y covering every shape, not only maximal ones; SoPlex, the rational simplex and HiGHS agreeing on random instances with costs over up to 150 orders of magnitude; exact scaling by 10^±80; the fallbacks when SoPlex is missing or fails and when HiGHS returns a wrong answer; Y\* non-decreasing in k and inside the analytic bounds of the large-N law; the closed forms up to N = 200; and the float path against exact Y\* for every k at N = 60–120.

- the single-coherence X-state program (`tests/test_xstate.py`), each against an independent reference: with flip-symmetric populations p(z) = p(z̄) (white, depolarizing and dephasing noise and their mixtures, N = 20–200) the exact rational covering LP (SM Corollary 1); the k = 1 closed form (Ha–Han–Kye), R = γ^{N/2} for damping at k = 1, and the Dür–Cirac and fidelity-1/2 white-noise thresholds; the full program over every partition and string at N = 3–6 (its own cvxpy model); CLARABEL and MOSEK on the same programs; monotonicity in γ and k, homogeneity in (P, c), and unchanged values when non-maximal shapes are added; random k-producible states never certified deeper than k; the grouped (confidence-region) program against the shell program; 3σ never above the point estimate; and the paper's numbers: γ\*₂₅(100) = 0.497 with every bisection step certified, γ_√ = 0.350, and D ≥ 34 (point) and ≥ 29 (3σ) for the IBM data, with a 34-producible state reproducing its P_w and C.

**Test data.** `tests/data/bigcats_kingston_N100_raw.json` holds the raw (unmitigated, not post-selected) Hamming-weight distribution and parity amplitude of the 100-qubit GHZ on `ibm_kingston`. They were derived from the data of Javadi-Abhari et al., [github.com/ajavadia/big-cats](https://github.com/ajavadia/big-cats) (Apache License 2.0), and the file records its provenance.

## Reproducing the paper

The folder `paper/` regenerates every figure, table and quoted number of the paper from `ghzdepth` and the small data files shipped here. Run the scripts from the repository root with `pip install -e ".[paper]"`; outputs go to `paper/output/`.

| Paper item | Script | Runtime |
|---|---|---|
| Fig. 1 (depth staircase of white-noise GHZ) | `python paper/ystar_table.py`, then `python paper/fig1_main.py` | seconds |
| SM "Exact values": Y\* for every k at every N ≤ 62 | `python paper/ystar_table.py --all` (also checks the 203 values of `tests/data/ystar_sample.csv`) | about 10 s |
| Fig. 2 (four criteria under local depolarizing noise, N = 100) | `python paper/fig2_criteria.py` | about 1.5 min on 4 cores |
| Main-text numbers: 3/11 and 7/15 at N = 4, x\*₄₉(100), D ≥ 84 at q = 0.1, the white-noise comparison at D > 25, IBM F = 0.067 and D ≥ 34 | `python paper/text_numbers.py` | about 40 s |
| Table I and the SM table of all rows (certified depth of raw public data at 3σ) | `python paper/tables.py` | about 1 min on 4 cores |

The data behind the tables:
- `tests/data/bigcats_kingston_N100_raw.json`: IBM, 100 qubits ([Big cats](https://github.com/ajavadia/big-cats), Apache License 2.0). `python paper/extract_bigcats.py DIR` rebuilds it from the two downloaded source files named in its docstring.
- `paper/data/nquire_ibm.json`: Hamming-weight counts, C and σ_C of the six IBM runs of the NQUIRE release ([doi:10.5281/zenodo.23340620](https://doi.org/10.5281/zenodo.23340620), CC BY 4.0). `python paper/extract_nquire.py ghz-benchmarking.zip` rebuilds it from the 219 MB release. Here C = (1/N) Σⱼ (−1)ʲ Mⱼ over the N parity settings, with σ_C = [Σⱼ (1 − Mⱼ²)/m]^{1/2}/N for m shots per setting.
- `paper/data/published_PC.csv`: P_GHZ and C with their published errors, for trapped ions (Monz et al. 2011) and Rydberg atoms (Omran et al. 2019).

## References

* L. Lyu, *Exact Entanglement Depth of Noisy GHZ States*, [arXiv:2612.13849](https://arxiv.org/abs/2612.13849).
* W. Dür and J. I. Cirac, *Classification of multi-qubit mixed states: separability and distillability properties*, [arXiv:quant-ph/9911044](https://arxiv.org/abs/quant-ph/9911044); [Phys. Rev. A 61, 042314 (2000)](https://doi.org/10.1103/PhysRevA.61.042314).
* K.-C. Ha, K. H. Han and S.-H. Kye, *Separability of multi-qubit states in terms of diagonal and anti-diagonal entries*, [arXiv:1803.00175](https://arxiv.org/abs/1803.00175); [Quantum Inf. Process. 18, 34 (2019)](https://doi.org/10.1007/s11128-018-2145-x).
* O. Gühne, G. Tóth and H. J. Briegel, *Multipartite entanglement in spin chains*, [arXiv:quant-ph/0502160](https://arxiv.org/abs/quant-ph/0502160); [New J. Phys. 7, 229 (2005)](https://doi.org/10.1088/1367-2630/7/1/229).
* Y. Hong, T. Gao and F. Yan, *Detection of k-partite entanglement and k-nonseparability of multipartite quantum states*, [arXiv:2012.02987](https://arxiv.org/abs/2012.02987); [Phys. Lett. A 401, 127347 (2021)](https://doi.org/10.1016/j.physleta.2021.127347).
* A. Javadi-Abhari et al., *Big cats: entanglement in 120 qubits and beyond*, [arXiv:2510.09520](https://arxiv.org/abs/2510.09520).
* T. Monz et al., *14-qubit entanglement: creation and coherence*, [arXiv:1009.6126](https://arxiv.org/abs/1009.6126); [Phys. Rev. Lett. 106, 130506 (2011)](https://doi.org/10.1103/PhysRevLett.106.130506).
* A. Omran et al., *Generation and manipulation of Schrödinger cat states in Rydberg atom arrays*, [arXiv:1905.05721](https://arxiv.org/abs/1905.05721); [Science 365, 570 (2019)](https://doi.org/10.1126/science.aax9743).
* S. Hernández et al., *Cross-Platform Benchmarking of GHZ-State Generation in Quantum Processors via Cloud Services*, [arXiv:2611.14114](https://arxiv.org/abs/2611.14114); data: S. Hernández López, U. Aseginolaza and G. Valverde, *Cross-Platform Benchmarking Data*, Zenodo (2026), [doi:10.5281/zenodo.23340620](https://doi.org/10.5281/zenodo.23340620).
