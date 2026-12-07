# Scientific audit: TV inpainting by preconditioned Douglas-Rachford

Date: 7 December 2026. Branch: `audit/scientific-audit-2026-12`, started from `main` at `dcc0d5f`.
Scope: the three items the 7 October 2026 status audit asked to check (optimisation formulation,
convergence assumptions, numerical comparisons), plus environment and provenance.
Everything stated as verified below was run or checked on this machine (Apple M3 Pro, macOS, CPU
only, Python 3.12.2, numpy 2.5.5, scipy 1.18.1, scikit-image 0.26.0, cvxpy 1.9.4 with Clarabel).
Things that were not checked are listed in Section 7.

Commits on this branch:

| commit | content |
|---|---|
| `8fb1009` | uv environment and lockfile, 41 new independent tests, `divergence` edge-case fix, untrack `__pycache__` |
| next commit (see `git log`) | audit report, `benchmark/audit_claims.py` with spread and paired statistics, README corrections |

## 1. Formulation: what the code solves

Image $f\in\mathbb{R}^{M\times N}$ (grey values 0 to 255), known set $\mathcal K$ (`known`, True =
data), hole $\mathcal H$ = complement. The code (`tvinpaint/solver.py`, `operators.py`) solves

$$
\min_{u\in\mathbb{R}^{M\times N}}\ \sum_{i,j}\sqrt{(\partial_y u)_{ij}^2+(\partial_x u)_{ij}^2}
\quad\text{subject to}\quad u_{ij}=f_{ij}\ \ \forall (i,j)\in\mathcal K,
$$

* **Data term:** a hard constraint (indicator of the affine set $C$), no fidelity weight, no noise
  model. Values of $f$ in the hole are never data; they enter only through the warm start.
* **TV variant:** isotropic, $\|\nabla u\|_{2,1}$. Verified by an explicit 45-degree ramp, where the
  isotropic and anisotropic values differ (`test_tv_energy_is_isotropic_not_anisotropic`).
* **Discrete gradient:** forward differences. $(\partial_y u)_{ij}=u_{i+1,j}-u_{ij}$ for $i<M$ and 0 in
  the last row; $(\partial_x u)_{ij}=u_{i,j+1}-u_{ij}$ for $j<N$ and 0 in the last column (homogeneous
  Neumann). `divergence` is exactly $-K^\top$. Both are checked entry by entry against an independently
  built sparse matrix (`test_gradient_and_divergence_equal_explicit_matrices`), which is stronger
  than the inner-product adjoint test that already existed.
* **Weights:** none in the model. The parameter `alpha` and the steps `sigma`, `tau` only scale the
  dual variable. The code effectively minimises $(\alpha/\tau)\,\mathrm{TV}(u)$ over $C$, which has the
  same minimisers for every $\alpha/\tau>0$. Step-size invariance of the optimum is tested at
  $\sigma\tau\in\{0.5,1,2\}$ (existing test) and against CVXPY at $\sigma\tau\in\{0.5,2\}$ (new).
* **Canonical inputs:** `u0.png` is RGB with three identical channels and `lossregion.png` is strictly
  0/255, so reading channel 0 and thresholding at 255 loses nothing (checked).
* **Existence:** the objective is a finite convex function, $C$ is a non-empty affine set, and with at
  least one known pixel on the connected grid the TV is coercive on $C$. So a minimiser exists, and
  because $F=\|\cdot\|_{2,1}$ is finite everywhere, strong duality holds and a saddle point exists.
  The minimiser is **not unique** in general, so tests compare optimal energies, not pixels.

### Mismatches between code, README and the technical documentation

| # | where | mismatch | status |
|---|---|---|---|
| F1 | README, Findings | "hole PSNR falls by 6 to 18 dB ... for every method". Recomputed: 6.0 to 17.6 dB for harmonic, biharmonic and converged TV; up to 27.0 dB for the 200-iteration TV runs (phantom) | **corrected** in README |
| F2 | README, Convergence | losses "0.6 dB (16 px blocks)" and historical "1.0 dB" are the values for **32 px blocks** (16 px inradius), all five images. For 16 px blocks the loss is −0.07 dB (verified) and −0.04 dB (historical) | **corrected** |
| F3 | README, Edges | "advantage appears with thin damage on the phantom (0.72 versus 0.55)": those numbers are for the canonical mask (inradius 18 px), which is not thin. The qualitative claim holds for scratches (0.85 versus 0.68) | **corrected**; both values given |
| F4 | README, Texture | "3 to 17 %" did not say which mask; it is the 32 px blocks. The Laplacian-energy ratio is 0 for harmonic by construction, so it cannot rank TV against harmonic | **corrected**, caveat added |
| F5 | README, Problem | "zero in the last row and column" did not say that only the y-difference is zero in the last row and only the x-difference in the last column | **clarified** |
| F6 | README | "47 tests"; `pip install` without versions | **updated** (88 tests; uv + lockfile) |
| F7 | `benchmark/results/run_metadata.json` | records `repo_head` `02e8be2`, a commit that contains neither `tvinpaint/` nor `benchmark/`. The committed results were produced from an uncommitted working tree | **resolved by reproduction**: rerun at `dcc0d5f` (Section 4) matches to 4e-9 dB. The original metadata file is left unchanged as a historical record |
| F8 | `docs/Image_Inpainting_Technical_Documentation.md` and PDF | describe the historical notebook implementation (forward sweep, raw iterate), as the README already states | not changed; still a limitation |
| F9 | `tvinpaint/operators.py` | `divergence` raised `IndexError` on grids with 1 row or 1 column | **fixed** in `8fb1009`; bit-identical on every grid of at least 2 x 2 (checked on 2x2, 2x3, 5x7 and 436x455) |

No mismatch was found between the code and the documented problem (isotropic TV, hard constraint,
Neumann forward differences, no weight).

## 2. Algorithm: derivation and convergence conditions

Saddle-point form: $\min_u\max_p\ \langle Ku,p\rangle+\delta_C(u)-\delta_{B_r}(p)$ with $K=\nabla$ and
$B_r=\{p:|p_{ij}|_2\le r\}$. Here $\delta_{B_r}$ is the conjugate of $r\|\cdot\|_{2,1}$. Bredies and
Sun's PDR (2015, Table 2.1) with step $s>0$, $T=I+s^2K^\top K$ and a preconditioner $M$ reads:

$$
\begin{aligned}
b^k&=\bar u^k-sK^\top\bar p^k,\qquad u^{k+1}=u^k+M^{-1}(b^k-Tu^k),\qquad p^{k+1}=\bar p^k+sKu^{k+1},\\
\bar u^{k+1}&=\bar u^k+P_C(2u^{k+1}-\bar u^k)-u^{k+1},\qquad
\bar p^{k+1}=\bar p^k+P_{B_r}(2p^{k+1}-\bar p^k)-p^{k+1}.
\end{aligned}
$$

**Mapping to the code:** $s=\sigma\tau$, $r=\alpha/\tau$, $T=\lambda I-\mu\Delta$ with $\lambda=1$ and
$\mu=(\sigma\tau)^2$. $M$ is the operator realised by `n_sweeps` red-black Gauss-Seidel sweeps
started from the previous $u$. The returned `res.u` is $P_C(2u^{k+1}-\bar u^k)$.
`test_iteration_equals_textbook_pdr` transcribes the five lines above with explicit matrices, extracts
$M^{-1}$ column by column from the sweep routine, and matches all four state variables of
`pdr_inpaint` to $10^{-9}$ relative after 25 iterations. This holds for $(\sigma,\tau,\alpha)$ =
$(14,1/14,1)$, $(14,2/14,1)$ and $(3,0.1,2.5)$.

**Proximal operators:**

| operator | closed form | independent check |
|---|---|---|
| $P_C$ (`prox_data`) | copy $f$ on $\mathcal K$, keep the hole | CVXPY projection, < 1e-7 |
| $P_{B_r}$ (`prox_dual_ball`) | $p_{ij}/\max(1,|p_{ij}|_2/r)$, including $p_{ij}=0$ | CVXPY projection at $r\in\{0.3,1,14\}$, < 1e-6 r |
| prox of $\gamma\|\cdot\|_{2,1}$ via Moreau | $v-P_{B_\gamma}(v)$ (group shrinkage) | CVXPY at $\gamma\in\{0.5,2\}$, < 1e-6 |

**Convergence conditions** (Bredies and Sun 2015, Theorem 2.3, with feasible preconditioners as in
their Definition 2.9 and Propositions 2.12 and 2.14, as summarised in the technical documentation,
Sections 6.5 and 6.6):

1. *Convexity and existence of a saddle point.* Satisfied (Section 1).
2. *Step size.* Any $s>0$. Unlike PDHG there is no $s^2\|K\|^2<1$ restriction.
   $\|K\|^2=4\sin^2\frac{\pi(M-1)}{2M}+4\sin^2\frac{\pi(N-1)}{2N}<8$ is checked against the SVD
   (`test_operator_norm_matches_closed_form`), but PDR does not need it.
3. *Feasible preconditioner:* $M$ self-adjoint, positive definite, $M-T\succeq0$.
   * **Symmetric sweep (verified default): satisfied numerically.** On a 6x5 grid, for 1, 2 and 3
     sweeps (3 is the shipped setting) and $\sigma\tau\in\{0.5,1,2,4\}$, $\|M-M^\top\|/\|M\|<10^{-12}$,
     $\lambda_{\min}(M)\ge1.01$, and $\lambda_{\min}(M-T)\ge-2.4\times10^{-16}\|T\|$ (zero to round-off).
     Before this audit only 1 sweep at $\sigma\tau=1$ had been tested.
   * **Forward sweep (historical notebooks): violated** in every configuration tested. With 3 sweeps
     at $\sigma\tau=1$, the relative asymmetry is 0.046 and $\lambda_{\min}(M-T)=-0.038\|T\|$. The
     historical result is therefore **not covered by the convergence theorem**. It converges
     empirically on the small CVXPY problem (`test_historical_legacy_solver_also_reaches_the_optimum_on_a_small_problem`)
     and on the benchmark.
4. *What the theorem gives:* convergence of the iterates to a saddle point, with no rate. Because the
   minimiser is not unique, the limit can depend on the warm start. The benchmark measures this as at
   most 0.16 dB (README; `run_init_check.py`, Section 4).

The theorem's statement was taken from the repository's own documentation. The original paper was
not re-read for this audit (Section 7).

## 3. Verification: tests added

`tests/test_audit_independent.py` adds 41 test cases, for 88 in total. All are deterministic and
offline, and need no GPU. The whole suite (`uv run pytest -q`) takes about 10 s on this machine.

| requirement | test(s) |
|---|---|
| each proximal operator | `test_prox_dual_ball_matches_cvxpy_projection`, `test_prox_data_matches_cvxpy_projection`, `test_prox_of_isotropic_tv_norm_via_moreau_matches_cvxpy` (plus the existing projection, idempotence and Moreau tests) |
| gradient/divergence adjoint and boundary conditions | `test_gradient_and_divergence_equal_explicit_matrices` (also 1-pixel grids), `test_operator_norm_matches_closed_form` (plus the existing inner-product test) |
| known pixels unchanged | existing bit-exact tests for 1, 40 and 400 iterations in both modes; also asserted in the CVXPY test |
| objective decrease, gap and fixed-point residual | `test_energy_gap_kkt_residuals_and_fixed_point_residual_shrink` on 3 seeds: energy gap to the CVXPY optimum, complementarity $r\,\mathrm{TV}(u)-\langle\nabla u,p\rangle$, dual infeasibility $\max_{\mathcal H}|\operatorname{div}p|$, and the fixed-point residual $\|(\bar u,\bar p)^{k+1}-(\bar u,\bar p)^k\|$ |
| independent reference solver | `test_agrees_with_cvxpy_reference_optimum` (interior point, Clarabel), `test_cvxpy_agreement_away_from_sigma_tau_one` (plus the existing PDHG cross-check) |
| algorithm identity and preconditioner | `test_iteration_equals_textbook_pdr`, `test_symmetric_sweeps_give_a_feasible_preconditioner`, `test_forward_sweep_is_not_a_feasible_preconditioner` |
| metrics and fairness | `test_psnr_matches_scikit_image_reference`, `test_baselines_ignore_the_hole_fill_value`, `test_harmonic_baseline_matches_cvxpy_quadratic_counterpart` |

**Stated tolerances and observed values.** These are from a 12 x 14 problem with 35 % random dropout
plus a 5 x 5 block; the CVXPY optimum is 1691.87.

| iterations | relative energy gap | complementarity / optimum | max dual infeasibility / r |
|---:|---:|---:|---:|
| 10 | 9.0e-1 | 6.2e-1 | 8.3e-1 |
| 100 | 2.3e-4 | 5.5e-4 | 7.2e-3 |
| 1000 | 3.3e-8 | 4.0e-8 | 2.3e-7 |
| 2000 | below the Clarabel tolerance (−2.7e-10) | 5.8e-10 | 3.7e-9 |

The tests assert a relative gap below 1e-6 at 1000 iterations, at least a 1000-fold reduction of all
four diagnostics from k = 20 to k = 1000, and a decrease from k = 20 to k = 100. The returned iterate
is exactly feasible, so its energy is a certified upper bound on the optimum. The energy is **not**
required to decrease at every iteration, because Douglas-Rachford does not guarantee that; the
existing test checks that it does not drift back up. The pixelwise distance to the CVXPY solution
levels off at 1.7e-3 grey levels, consistent with a non-unique minimiser or the interior-point
tolerance.

## 4. Numerical comparisons: reproduction

**Full benchmark rerun.** Command:
`nice -n 10 uv run python benchmark/run_benchmark.py --workers 3 --out benchmark/results_rerun`.
This is 95 cases at code `dcc0d5f` and took 1240 s. The rerun output is not committed because it is
identical to the committed CSVs.

* All 760 rows match the committed `benchmark_results.csv`. Maximum absolute differences: hole PSNR
  4.1e-9 dB, hole SSIM 9.4e-13, TV energy 2.5e-7, known-pixel violation 0. This holds despite
  different numpy and scipy versions (2.5.5 and 1.18.1 against the original 2.0.0 and 1.13.1).
* `benchmark/analyze.py` run on the committed CSVs regenerates `tables.md` and the summary CSVs
  byte for byte.
* Every number in the README Benchmark section was recomputed by the new script
  `benchmark/audit_claims.py`. All match except F1 to F4 (Section 1), which are labelling or scope
  errors, not wrong computations. Output: `benchmark/results/audit_spread.md` and `audit_claims.json`.

**Fairness and like-for-like checks:**

| check | finding |
|---|---|
| same input | every method gets the same `f` and `known`. Harmonic and biharmonic outputs do not depend on the hole fill value (tested), so no method sees extra information |
| tuning | harmonic, biharmonic, mean fill and damaged have no parameters. TV uses fixed settings (σ = 14, τ = 1/14, 3 sweeps) chosen before evaluation; sensitivity was run only on the held-out `moon` and `coins` images. No oracle best-iteration is reported anywhere: the "TV verified, 1500 it" column is a fixed budget |
| **not like-for-like** | the "TV historical, 200 it" and "TV verified, 200 it" columns are **unconverged** iterates compared with exact solves (harmonic) and a direct solver (biharmonic). They measure the shipped budget, not the TV model. Model-level comparisons should use the 1500-iteration column. The README states this |
| **not like-for-like** | biharmonic is scikit-image's discretisation, not the solver's gradient; harmonic is the exact quadratic counterpart (tested against CVXPY) |
| metrics | PSNR matches `skimage.metrics.peak_signal_noise_ratio` on the full image and on the hole (tested). Images are clipped to [0, 255] before metrics, identically for every method; this can only help biharmonic, the one method that overshoots. Hole SSIM is the mean of scikit-image's 7 x 7 uniform-window SSIM map over hole pixels, so windows reach into known pixels and SSIM is inflated. The README already says to use hole PSNR |
| masks and images | documented in `tvinpaint/data.py` and `benchmark/README.md`: 5 images bundled with scikit-image (no download), 6 synthetic mask families × 3 seeds, area matched at 16.2 %, plus the single canonical mask |
| randomness | mask seeds only; the solvers are deterministic. Spread is now reported (below) |

**Spread across seeds** (hole PSNR in dB, mean over the four real-content images; ± is the sd of the
three per-seed means; full table in `benchmark/results/audit_spread.md`):

| mask | harmonic | biharmonic | TV 1500 it |
|---|---|---|---|
| dropout | 28.10 ± 0.11 | 29.15 ± 0.14 | 29.17 ± 0.08 |
| blocks 8 | 21.70 ± 0.16 | 22.33 ± 0.11 | 21.60 ± 0.14 |
| scratches | 24.55 ± 0.20 | 25.58 ± 0.18 | 25.25 ± 0.52 |
| blocks 16 | 19.57 ± 0.14 | 19.81 ± 0.12 | 19.05 ± 0.10 |
| blocks 32 | 17.29 ± 0.43 | 16.46 ± 0.25 | 16.50 ± 0.62 |
| canonical (1 realisation) | 20.88 | 20.91 | 20.78 |
| blocks 64 | 16.39 ± 0.53 | 15.13 ± 0.46 | 16.05 ± 0.91 |

Paired per-case differences on the 76 real-content cases. The CI is a percentile bootstrap over
cases; cases share images, so this is descriptive, not a significance test.

| comparison | mean | median | 95 % CI | first method better |
|---|---:|---:|---|---:|
| TV 1500 it − harmonic | −0.00 | −0.26 | [−0.27, +0.30] | 28 / 76 |
| TV 1500 it − biharmonic | −0.14 | −0.25 | [−0.48, +0.19] | 31 / 76 |
| TV 200 it (verified) − harmonic | −0.95 | −0.46 | [−1.57, −0.37] | 22 / 76 |
| TV 200 it verified − historical | +0.13 | +0.00 | [+0.08, +0.17] | 54 / 76 |

This supports the README's careful wording: converged TV is indistinguishable from the quadratic
baselines on average, with a regime-dependent advantage on piecewise-constant content with thin
damage. It does not support any claim that TV is better in general.


## 4b. Canonical case and side experiments (rerun)

All four side scripts were rerun at `dcc0d5f` with `nice -n 10 uv run python benchmark/<script>.py`.
Each one overwrites its committed output, so each output was compared field by field with the
committed version, excluding timing and environment fields, and the committed files were then
restored.

| script | wall time (loaded machine) | max relative difference from the committed result |
|---|---:|---:|
| `reproduce_canonical.py` | 122 s | < 1e-9 (every energy, violation, hole statistic and difference) |
| `run_init_check.py` | 236 s | < 1e-8 |
| `run_noise.py` | 118 s | 2.8e-12 |
| `run_sensitivity.py` | 210 s | 4.8e-16 |

These reproduce the README's canonical table exactly:

| quantity | historical `u_dr` | verified `u` |
|---|---:|---:|
| TV energy | 1,408,290 | 1,407,541 |
| maximum deviation on known pixels | 1.45 | 0 |
| hole mean | 74.34 | 73.77 |
| relative distance to the 2000-iteration limit | 6.07e-2 | 5.30e-2 |

The historical-versus-verified difference is also reproduced: 0.98 % relative L2 over the whole
image, 2.36 % over the hole, at most 15.5 grey levels, and 15.5 % of hole pixels differ by more than
one grey level.

Also reproduced:

* The warm-start sensitivity of the converged reference: at most 0.16 dB.
* The 1000-to-1500-iteration movement of the reference: at most 0.197 dB.
* The staircasing numbers for the smooth image (seed 0, 64 px blocks; recomputed directly). Per-block
  RMSE is 0.38 to 7.79 for TV, 1.03 to 3.92 for harmonic and at most 0.31 for biharmonic; TV beats
  harmonic in 2 of 8 blocks.

**Timing was not reproduced under comparable load.** At load average 52, the 200-iteration medians
were 3.64 s (historical) and 4.51 s (verified), against 2.3 to 3.3 s and 3.5 to 4.2 s at load 3 to 5 in
the README. The measured ratio (1.24) is below the README's "30 to 50 % slower per iteration".
Treat runtime claims as indicative only.

## 5. Environment and resources

* `pyproject.toml` + `uv.lock`, Python 3.12.2, CPU only. `.venv` is 218 MB and reuses uv's shared
  cache. CVXPY (with Clarabel, SCS, OSQP and HiGHS) is in the `dev` dependency group.
* No dataset was downloaded; all benchmark images ship with scikit-image.
* Before the long runs: 18 GB free disk (96 % used), 45 % memory free, load average 22 to 50 from
  other sessions. The benchmark was run at `nice 10` with 3 workers, single-threaded BLAS.
* There is no CI. The test suite is fast and offline, so it is ready for CI, but none was added.

## 6. Defects found and fixed

1. `divergence` crashed on 1-pixel-wide grids (F9). Fixed and tested; bit-identical otherwise.
2. README labelling and scope errors F1 to F5. Corrected in README.
3. Benchmark provenance (F7). Results reproduced from committed code; this report records the
   commit.
4. Tracked `__pycache__` files. Untracked, and a `.gitignore` added.

No defect was found in the solver, the proximal operators, the baselines or the metrics.

## 7. Remaining limitations (not verified, or out of scope)

* The Bredies and Sun paper itself was not re-read. Theorem 2.3, Definition 2.9 and Propositions
  2.12 and 2.14 are taken from the repository's documentation. The preconditioner conditions they
  state were verified numerically on small grids only; the general proof is the paper's.
* Preconditioner feasibility was checked on a 6 x 5 grid. The same property on 436 x 455 follows from
  the SGS construction but was not computed (the dense matrix is too large).
* The historical solver (forward sweep) has no convergence guarantee; its convergence is empirical.
* The technical documentation (Markdown and PDF) still describes the historical implementation.
* The model is noise-free and hard-constrained, with greyscale images only. There is no
  noise-aware (penalised) variant, no colour TV, and no stopping criterion: the iteration count is
  fixed, and 200 iterations are not converged for holes above about 15 px inradius.
* The benchmark has five images at one resolution. The edge, texture and staircasing indices are
  magnitude-based. Hole SSIM is inflated by window overlap with known pixels.
* Runtime numbers in the README come from a loaded machine and were not re-measured under controlled
  load; the canonical rerun timing (Section 4b) is also from a loaded machine.
* No CI was added.

## 8. Recommended label

**Recommendation: STRONG TO DISCUSS WITH QUALIFICATIONS.** This is a recommendation; the decision
is yours.

Evidence for "strong":

* The formulation is stated exactly and matches the code. The code is shown to be Bredies and Sun's
  PDR, line by line, with an extracted preconditioner.
* The preconditioner is shown to be feasible at the shipped settings and away from $\sigma\tau=1$.
* The solver reaches an independent interior-point optimum to below 1e-6 relative, and the gap, KKT
  and fixed-point residuals all shrink.
* The full benchmark reproduces to 4e-9 dB from committed code.
* The README claims are cautious and, after F1 to F4, numerically correct.

Qualifications to state when discussing it:

1. The historical (notebook) result used a forward sweep that falls outside the convergence theorem.
   The corrected solver is the one with the guarantee.
2. The headline benchmark finding is a **null result**: converged TV matches harmonic inpainting on
   average (mean −0.00 dB, CI −0.27 to +0.30), with gains only on piecewise-constant content and
   thin damage.
3. The default 200 iterations are not converged for large holes.
4. It is a hard-constrained, noise-free greyscale model on a small benchmark.

The other labels:

* "STRONG TO DISCUSS" without qualifications would overstate items 1 to 4.
* "DISCUSS WITH QUALIFICATION" would understate the verification evidence, which is now independent
  and reproduced.
* "AUDIT PENDING" no longer applies to the three items the October audit listed.
