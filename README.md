# TV Inpainting via Preconditioned Douglas-Rachford Iteration

Total variation (TV) inpainting of missing image regions, solved with the Preconditioned
Douglas-Rachford splitting of Bredies and Sun. The default solver uses NumPy. The optional
multigrid solver uses SciPy.

The `tvinpaint` package contains the verified implementation and both notebooks call it.
The repository also includes tests and a quantitative benchmark against known ground truth.

---


## Project overview

Image inpainting fills in missing parts of an image using information from the pixels that remain. This project studies a classical mathematical approach based on total variation (TV), which favours reconstructions that preserve sharp edges while avoiding unnecessary oscillation.

The problem is formulated as a constrained convex optimization problem: known pixels must remain exactly unchanged, while the missing region is reconstructed by minimizing total variation. The numerical solver uses a preconditioned Douglas-Rachford splitting method.


## Scope and verification at a glance

| | |
|---|---|
| **Problem** | Hard-constrained, noise-free, greyscale total-variation inpainting |
| **Method** | Preconditioned Douglas-Rachford splitting (Bredies and Sun, Table 2.1) with a symmetric red-black Gauss-Seidel preconditioner and an exactly feasible returned iterate |
| **Convergence** | The preconditioner is feasible in the sense of Bredies and Sun (Def. 2.9, Prop. 2.12 and 2.14), so their Theorem 2.3 applies; the original forward sweep is available for historical comparisons |
| **Verification** | 95 offline tests, run in CI: operators against explicit matrices, proximal operators and the optimum against an interior-point solver (CVXPY), line-by-line equivalence with the published iteration, exact known-pixel feasibility, shrinking gap and fixed-point residuals |
| **Benchmark** | 95 cases with known ground truth, reproduced from the committed code to within 1e-8 dB; verified TV at 1,500 iterations matches harmonic inpainting on average and is better on piecewise-constant images with thin damage |
| **Qualifications** | Default benchmark uses exact greyscale data and a fixed iteration budget. Optional colour, noise-aware and solver modes are documented below. |
| **Details** | [`docs/SCIENTIFIC_AUDIT.md`](docs/SCIENTIFIC_AUDIT.md) |

## Problem

Given a damaged image $f$ whose pixels in a loss region $\Omega''$ are missing, reconstruct $u$ by solving

$$\min_{u} \|\nabla u\|_{2,1} \quad \text{subject to} \quad u = f \text{ on } \Omega' = \Omega \setminus \Omega'',$$

with the forward-difference gradient (the vertical difference is zero in the last row and the
horizontal difference is zero in the last column, i.e. homogeneous Neumann boundary conditions) and the isotropic discrete TV
$\|p\|_{2,1}=\sum_{ij}\sqrt{(p^y_{ij})^2+(p^x_{ij})^2}$.

The default model treats known pixels as exact. Scaling TV by a positive constant leaves
this constrained minimization problem unchanged. The optional noise-aware model adds
quadratic fidelity on the known pixels, which lets the solver adjust noisy observations.

## Quick start (verified implementation)

```bash
uv sync                                   # project environment from uv.lock (CPU only, ~310 MB on macOS)
uv run python -m tvinpaint                # inpaints u0.png with lossregion.png -> reconstruction.png
uv run python -m tvinpaint --iters 1500   # more iterations for large holes (see Convergence)
uv run pytest -q                          # 95 tests, offline, about 10 s
```

```python
from tvinpaint import pdr_inpaint

res = pdr_inpaint(f, known, iters=200)    # f: 2-D float image, known: boolean mask (True = data)
u = res.u                                 # the solution; u == f on the known pixels exactly
```

`res.u` is the feasible Douglas-Rachford iterate `u_test = P_C(2u - u_bar)`. It equals `f` on the
known pixels bit for bit, and converges to the same limit as the raw iterate (Bredies and Sun,
Remark 2.4). The raw iterate is available as `res.u_dr`.

### Reconstruct your own image

Use a greyscale image and a binary PNG mask of the same width and height. In the mask,
black (0) marks known pixels and white (255) marks pixels to fill. Open the mask before
running to check that its white regions cover the damage.

```bash
uv run --locked python -m tvinpaint --image damaged.png --mask mask.png \
  --iters 1500 --out repaired.png
```

With the default verified solver, the terminal reports `max |u - f| on known pixels 0`.
Inspect the filled regions in the saved PNG, especially large holes and textured areas.
If the result still changes visibly at a higher iteration count, increase the budget.
When a clean original is available, measure PSNR on the masked pixels to assess accuracy.

## Notebooks and historical comparison

### View on GitHub

Both notebooks include saved plots. Open [Image Inpainting](Image_Inpainting.ipynb) to see the
example reconstruction, or [Image Inpainting with Historical Comparison](Adebanji_Image_Inpainting.ipynb)
to compare it with the original result.

### Run in VS Code

From the repository directory, run `uv sync --locked` to install the project and its notebook
kernel (`ipykernel`) in `.venv`. Open the repository in VS Code with the Python and Jupyter
extensions installed. Open either notebook, choose `.venv/bin/python` in the kernel picker
(`.venv\Scripts\python.exe` on Windows), and click **Run All**.

| | Original notebooks (`legacy=True`) | Verified solver and current notebooks |
|---|---|---|
| Inner solver | Forward red-black Gauss-Seidel | Symmetric red-black-red Gauss-Seidel |
| Gauss-Seidel neighbour weight | `lamda` | `mu` |
| Reconstruction | Raw iterate | Projected iterate, which preserves all known pixels |

The original notebooks are available in [revision 1e69849](https://github.com/AdebanjiAdelowo/Image_inpainting/tree/1e69849).
Their numerical cells serve as the reference for the bit-for-bit `legacy=True` regression test.
The technical documentation records the original implementation and the three corrections
(Sections 7.6.3, 8.7 and 9.8).

### The canonical case, historical versus verified (200 iterations)

`u0.png` + `lossregion.png`, 436 x 455, 32,202 unknown pixels, sigma = 14, tau = 1/14, 3 sweeps,
warm start from `u0.png`. The canonical image has no clean original, so PSNR/SSIM cannot be computed on
it; the benchmark below transplants its loss mask onto images with known truth.

| | Historical (`u_dr`) | Verified (`u`) |
|---|---:|---:|
| TV energy | 1,408,290 | 1,407,541 |
| max abs deviation from $f$ on known pixels | 1.45 | 0 |
| mean of the reconstruction in the hole | 74.34 | 73.77 |
| relative distance to the 2000-iteration verified limit | 6.07e-2 | 5.30e-2 |
| runtime, single thread, Apple M3 Pro (machine load 3 to 5) | 2.3 to 3.3 s | 3.5 to 4.2 s |

The two outputs differ by 0.98 % (relative L2, whole image) and 2.4 % (hole only); 15 % of the hole
pixels differ by more than one grey level, at most by 15.5. About 90 % of that is the sweep change; the
constraint fix alone changes the hole by 0.19 % (at most 1.2 grey levels). The verified solver is
slightly closer to the limit at the same iteration count and 30 to 50 % slower per iteration (three
half-sweeps instead of two; the range reflects machine load).

### Verifying the bundled mask at 1,500 iterations

```bash
uv run --locked python -m tvinpaint --iters 1500 --out reconstruction_1500.png
```

The bundled mask has **32,202 masked pixels in 433 four-connected holes**. In the saved
reconstruction of `u0.png`, all masked pixels changed and all **166,178 known pixels**
were preserved exactly.

The same mask was applied to the five benchmark images with clean originals. The verified
solver processed all holes and preserved every known pixel exactly in each run.

| Image | PSNR on masked pixels (dB) |
|---|---:|
| Shepp–Logan phantom | 25.59 |
| Camera | 20.49 |
| Astronaut | 19.35 |
| Grass | 17.71 |
| Smooth | 47.38 |

In the saved phantom reconstruction, seven three-pixel holes stayed white, matching the
clean original exactly. A pixel can be reconstructed correctly and retain its input value.
To reproduce these five cases, run:

```bash
uv run --locked python benchmark/run_benchmark.py --limit 5 --workers 1 \
  --out /tmp/tvinpaint-canonical-check
```

In the resulting `benchmark_results.csv`, the `tv_converged` rows record the verified run
at 1,500 iterations.

## Algorithm

The TV minimisation is written as the saddle-point problem $\min_u\max_p \langle\nabla u,p\rangle + G(u) - F^*(p)$,
with $G$ the indicator of the data constraint and $F^*$ the indicator of the pointwise 2-norm ball, and
solved with the preconditioned Douglas-Rachford algorithm of

> *Preconditioned Douglas-Rachford Splitting Methods for Convex-Concave Saddle-Point Problems*
> Kristian Bredies, Hongpeng Sun, [SFB Report 2014-002](https://imsc.uni-graz.at/mobis/publications/SFB-Report-2014-002_2.pdf), 2014
> (SIAM J. Numer. Anal. 53(1), 2015)

Each iteration performs a preconditioned primal step (the linear system $(I-\mu\Delta)u=b$ solved
inexactly by red-black Gauss-Seidel), an exact dual update, and one reflection through each of the two
projections (onto the data set and onto the dual ball). The step parameters enter only through
$\sigma\tau$ (the linear system) and the dual-ball radius $\alpha/\tau$; the minimiser does not depend
on either, so they act as convergence-speed parameters.

One iteration of `pdr_inpaint` (`tvinpaint/solver.py`), with $\bar u, \bar p$ the Douglas-Rachford
auxiliary variables:

```mermaid
flowchart TD
    S["state ū, p̄"] --> B["b = ū + στ div p̄"]
    B --> GS["primal step: (λI − μΔ)u = b, μ = (στ)²<br/>inexact, n_sweeps red-black Gauss-Seidel sweeps<br/>(symmetric by default; forward with legacy=True)"]
    GS --> P["dual step: p = p̄ + στ ∇u"]
    GS --> RU["reflect through data set<br/>u_test = P_C(2u − ū): u = f on known pixels"]
    P --> RP["reflect through dual ball<br/>p_test = P_ball(2p − p̄), radius α/τ"]
    RU --> UB["ū ← ū + u_test − u"]
    RP --> PB["p̄ ← p̄ + p_test − p"]
    UB --> S
    PB --> S
    RU -.->|"returned as res.u"| OUT["feasible solution u_test"]
    GS -.->|"returned as res.u_dr"| RAW["raw iterate u"]
```

## Benchmark against known ground truth

Details, all tables and machine-readable results are in [`benchmark/`](benchmark/README.md).

* **Protocol.** Five 436 x 455 images (Shepp-Logan phantom, `camera`, grey `astronaut`, `grass` texture, an
  edge-free synthetic `smooth` image) times 19 masks covering about 16.2% of the image: the repository's canonical
  mask, random pixel dropout, thin scratches, and non-overlapping square blocks of side 8, 16, 32 and 64,
  three seeds each. 95 cases. Solver settings were fixed before any result was seen; nothing was tuned on
  the evaluation images (sensitivity studies use separate held-out images).
* **Baselines**, all given the identical damaged input: no restoration, mean fill, **harmonic**
  inpainting (the exact quadratic counterpart, $\min\sum|\nabla u|^2$ under the same constraint and
  gradient), and biharmonic inpainting (scikit-image).
* **Metric.** PSNR on the hole pixels only (range 255), because the constrained known pixels inflate
  whole-image numbers.

Mean hole PSNR (dB) over the four real-content images (phantom, camera, astronaut, grass) and seeds.
Seed-to-seed spread of these means is at most 0.9 dB (sd of the three per-seed means; largest for
verified TV at 1,500 iterations on 64 px blocks); per-image spreads, paired differences and bootstrap intervals are in
[`benchmark/results/audit_spread.md`](benchmark/results/audit_spread.md). The canonical mask is a single
fixed realisation and has no spread. All numbers in this section were reproduced to within 1e-8 dB by
an independent rerun from the committed code.

| mask | max distance to known pixel | harmonic | biharmonic | TV historical, 200 it | TV verified, 200 it | TV verified, 1500 it |
|---|---:|---:|---:|---:|---:|---:|
| pixel dropout | 1.6 px | 28.10 | 29.15 | 29.17 | 29.17 | 29.17 |
| blocks 8 | 4 px | 21.70 | 22.33 | 21.73 | 21.72 | 21.60 |
| scratches | 5.9 px | 24.55 | 25.58 | 25.22 | 25.23 | 25.25 |
| blocks 16 | 8 px | 19.57 | 19.81 | 19.14 | 19.16 | 19.05 |
| blocks 32 | 16 px | 17.29 | 16.46 | 15.96 | 16.18 | 16.50 |
| canonical mask | 18.4 px | 20.88 | 20.91 | 18.30 | 18.68 | 20.78 |
| blocks 64 | 32 px | 16.39 | 15.13 | 10.42 | 10.86 | 16.05 |

![Hole PSNR against maximum distance to a known pixel for each image and method](benchmark/figures/fig_psnr_vs_hole_size.png)

*Hole PSNR by maximum distance to a known pixel. Filled markers show the mean and standard
deviation over three synthetic-mask seeds. Hollow markers show the canonical mask.
The TV curves compare the historical 200-iteration run with the verified 1,500-iteration run.
The table above also includes the verified 200-iteration run.*

![Crops around one 64x64 hole for each image: ground truth, damaged input, and four reconstructions](benchmark/figures/fig_comparison_blocks64.png)

*Each row shows a crop around one 64 × 64 hole (seed 0). Each PSNR value uses all masked
pixels in the corresponding image.*

### Findings

This is not a universal ranking of inpainting algorithms; it covers five images and these mask families.

**Across the tested real-content cases in this benchmark, verified TV at 1,500 iterations and harmonic inpainting have
similar mean hole PSNR, with strongly regime-dependent results.** On the four real-content images,
verified TV at 1,500 iterations differs from harmonic by 0.00 dB on average (median -0.26 dB; TV is better in 28 of 76
cases) and from biharmonic by -0.14 dB (31 of 76). At the default 200 iterations the verified solver is
0.95 dB below harmonic on average (22 of 76). The regimes behave differently:

* TV's clearest advantage is for thin damage in piecewise-constant content: on the phantom, verified TV at 1,500 iterations
  beats harmonic by 2.9 dB (pixel dropout), 4.0 dB (scratches) and 2.1 dB (canonical mask), and
  biharmonic by 1.0, 2.0 and 0.9 dB.
* Wide holes reduce that advantage: on the same phantom, 16 to 32 px blocks are 1.1 to 1.3 dB worse than
  harmonic.
* Texture is flattened.
* Smooth content strongly favours the quadratic alternatives: on the edge-free image TV is 4.9 dB below
  harmonic and never beats either baseline.

Against doing nothing TV is a large gain (+22.7 dB over the damaged input and +13.6 dB over mean fill for
the historical solver, mean of all 95 cases), but that is a low bar.

* **Hole geometry affects quality.** At roughly 16.2% damaged area, hole PSNR falls by 6 to
  18 dB from pixel dropout to 64 px blocks on the four real-content images for harmonic, biharmonic
  and verified TV at 1,500 iterations (up to 27 dB for the unconverged 200-iteration TV runs).
* **Convergence and budget.** The default 200 iterations are not converged for large holes. Compared
  with 1500 iterations, the verified solver loses on average 0.6 dB (32 px blocks, 16 px inradius),
  2.3 dB (canonical mask) and 6.6 dB (64 px blocks), all five images; the historical solver loses
  1.0, 2.2 and 7.2 dB. On the darker
  phantom with the canonical mask the historical loss is 7.4 dB. Below about 8 px inradius the loss is
  under 0.1 dB. Error is not monotone in the iteration count (in 75 of 95 cases the best checkpoint is
  earlier than 1500 iterations, by under 0.25 dB on average). Use `iters=1500` for holes above about
  15 px inradius; the default stays at 200 for continuity with the historical result. The 1500-iteration
  reference moves by at most 0.20 dB relative to 1000 iterations, and a harmonic warm start changes it
  by at most 0.16 dB, so the longer run serves as a reference despite the non-uniqueness of TV minimisers.

  ![Relative distance to the 1500-iteration result and hole-PSNR deficit against iteration count, by mask](benchmark/figures/fig_convergence.png)

  *Convergence by hole size (symmetric sweep, all images). The dashed line marks the default 200
  iterations; the largest holes are still several dB short of the 1,500-iteration result there.*
* **Measured failure modes.**
  *Texture*: with 32 px blocks, verified TV at 1,500 iterations keeps 3 to 17 % of the true Laplacian energy in the hole (grass 3 %;
  harmonic keeps 0 % by construction, since it is discretely harmonic in the hole) and fills a
  64 px hole on `grass` with a flat patch.
  *Staircasing on smooth content*: on the edge-free image (seed 0, 64 px blocks) per-block RMSE is
  0.4 to 7.8 grey levels for verified TV at 1,500 iterations against 1.0 to 3.9 for harmonic and at most 0.31 for biharmonic;
  TV is better than harmonic in only 2 of the 8 blocks, and the error is a flat plateau.
  *Edges*: for holes of 32 px and larger, verified TV at 1,500 iterations keeps no more of the edge-band gradient than
  harmonic (0.184 versus 0.185 on the phantom); its advantage appears on the phantom with scratches (0.85 versus 0.68) and with the
  canonical mask (0.72 versus 0.55), and not on the natural images (camera: 0.41 versus 0.40 with
  scratches, 0.23 versus 0.24 with the canonical mask). This is a magnitude index and
  does not check that an edge is in the right place.
  *Accuracy versus distance* (64 px blocks, mean over the five images): all methods degrade with distance
  from known data; verified TV at 1,500 iterations is much worse than harmonic right next to the data (RMSE 27.8 versus 15.2
  grey levels in the first pixel) and comparable beyond about 8 px.
* **Noise on the known pixels** (hard-constrained benchmark): the hard constraint copies the
  noise, so whole-image PSNR is capped by the noise level; hole PSNR drops by about 1 dB at noise sd 30 for
  TV and harmonic on the real-content images, against 3.6 dB for biharmonic on `camera`.
* **Do the corrections change the conclusions?** No. The verified default differs from the historical
  solver by +0.15 dB in mean hole PSNR (range -2.0 to +1.5 dB over 95 cases, and -0.06 to +1.07 dB on the
  real-content images); the constraint fix alone changes it by at most 0.22 dB.

### Optional solver modes

The default is hard-constrained greyscale TV. Add `--colour` for joint RGB reconstruction,
`--noise-weight W` for quadratic fidelity on noisy known pixels, `--multigrid` for
symmetric V-cycles, and `--adaptive` for startup step adjustment.

```bash
uv run --locked python -m tvinpaint --image damaged-rgb.png --mask mask.png \
  --colour --noise-weight 1 --multigrid --adaptive --iters 1500 --out repaired-rgb.png
```

With a noise weight, the solver can change known pixels. Tune the weight to the noise
and intensity scale. A larger weight follows the known data more closely. The
[current technical guide](docs/Image_Inpainting_Technical_Documentation.md#current-implementation)
gives the objective, update equations and implementation details for all modes.

### Evaluation scope

The original benchmark uses five images at one resolution. The
[extended benchmark](benchmark/README.md#extended-benchmark) adds three deterministic images,
two resolutions, two mask areas and five seeds. These experiments support comparisons
within the tested regimes.

The extended benchmark uses masked-only SSIM and interior edge, texture and plateau
diagnostics. See the [benchmark guide](benchmark/README.md#extended-benchmark) for scoring
rules and the separate serial timing command. The original CSV runtimes reflect concurrent
benchmark runs. Historical serial timings and their recorded machine load are available in
[canonical_reproduction.json](benchmark/results/canonical_reproduction.json).

## Structure

```
Image_inpainting/
├── tvinpaint/                       # verified implementation (solver, operators, baselines, metrics, data)
│   └── __main__.py                  #   python -m tvinpaint
├── tests/                           # 95 tests: operators, prox, solver, CVXPY reference, baselines, metrics, CLI
├── benchmark/                       # protocol, scripts, results/*.csv|json, figures/, README.md
├── Image_Inpainting.ipynb           # verified reconstruction example
├── Adebanji_Image_Inpainting.ipynb  # verified and historical comparison
├── docs/                            # technical documentation (method, historical implementation, audit)
├── u0.png                           # damaged input image
└── lossregion.png                   # binary loss mask: black (0) = known, white (255) = unknown
```
