# Hole PSNR (dB) on the four real-content images, mean ± sd over seeds

sd = sd of the three per-seed 4-image means; [max sd] = largest across-seed sd of a single image. The canonical mask has one fixed realisation, so it has no seed spread.

| mask | harmonic | biharmonic | tv_shipped | tv_corrected | tv_converged |
|---|---:|---:|---:|---:|---:|
| dropout | 28.10 ± 0.11 [0.33] | 29.15 ± 0.14 [0.46] | 29.17 ± 0.07 [0.17] | 29.17 ± 0.07 [0.17] | 29.17 ± 0.08 [0.17] |
| blocks8 | 21.70 ± 0.16 [0.43] | 22.33 ± 0.11 [0.54] | 21.73 ± 0.15 [0.50] | 21.72 ± 0.14 [0.51] | 21.60 ± 0.14 [0.52] |
| scratch | 24.55 ± 0.20 [0.42] | 25.58 ± 0.18 [0.50] | 25.22 ± 0.27 [0.70] | 25.23 ± 0.28 [0.75] | 25.25 ± 0.52 [1.64] |
| blocks16 | 19.57 ± 0.14 [0.91] | 19.81 ± 0.12 [0.93] | 19.14 ± 0.11 [1.60] | 19.16 ± 0.12 [1.67] | 19.05 ± 0.10 [1.38] |
| blocks32 | 17.29 ± 0.43 [1.81] | 16.46 ± 0.25 [0.52] | 15.96 ± 0.31 [1.31] | 16.18 ± 0.35 [1.50] | 16.50 ± 0.62 [2.64] |
| canonical | 20.88 | 20.91 | 18.30 | 18.68 | 20.78 |
| blocks64 | 16.39 ± 0.53 [1.21] | 15.13 ± 0.46 [1.01] | 10.42 ± 0.13 [1.43] | 10.86 ± 0.12 [1.40] | 16.05 ± 0.91 [2.04] |

## Paired differences in hole PSNR (dB), per case

| comparison | cases | mean | median | 95 % bootstrap CI | first better |
|---|---:|---:|---:|---|---:|
| converged_minus_harmonic (real images) | 76 | -0.00 | -0.26 | [-0.27, +0.30] | 28 |
| converged_minus_biharmonic (real images) | 76 | -0.14 | -0.25 | [-0.48, +0.19] | 31 |
| verified200_minus_harmonic (real images) | 76 | -0.95 | -0.46 | [-1.57, -0.37] | 22 |
| verified200_minus_historical200 (real images) | 76 | +0.13 | +0.00 | [+0.08, +0.17] | 54 |
| historical_minus_damaged (all images) | 95 | +22.65 | +17.50 | [+19.54, +26.00] | 95 |
| historical_minus_meanfill (all images) | 95 | +13.55 | +9.36 | [+10.43, +16.91] | 85 |
| verified200_minus_historical200 (all images) | 95 | +0.15 | +0.01 | [+0.06, +0.23] | 69 |
| historical_feasible_minus_historical (all images) | 95 | +0.01 | +0.00 | [+0.00, +0.02] | 71 |
