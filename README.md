# Local Force Controls Exit Splitting in Symmetric Traps with Hidden Circulation

Numerical code and data for the manuscript by Yang Li. The scripts compute the probability of reaching the right threshold first, the mean time to reach either threshold, and the bias at a barrier top. The files in `numerics/` reproduce Figures 1–4 and Tables S1–S2.

## Reproduce Table S2 with Python alone

Run the commands from the repository root. This calculation uses 50-digit decimal arithmetic from the Python standard library and does not require a TeX installation.

```sh
python numerics/matched_mfpt.py
```

In [matched_mfpt.csv](numerics/matched_mfpt.csv), select the rows with `epsilon = 0.06`. The `mean_extrapolated` and `right_extrapolated` columns give the following values.

| Trap parameter c | Mean time to either threshold | Right-exit probability |
| ---: | ---: | ---: |
| −0.75 | 7.56880 × 10³ | 0.548091 |
| 0 | 1.65504 × 10⁶ | 0.548841 |
| +0.75 | 3.73370 × 10⁹ | 0.549126 |

The times are dimensionless. All three wells have an inward force of 0.75 at the right threshold.

## Redraw the figures from the archived data

The code was tested with Python 3.12, NumPy 2.5.4, SciPy 1.18.1, Numba 0.68.0, Matplotlib 3.11.2, and TeX Live 2025. Plotting uses the Matplotlib PGF backend. Install pdfLaTeX with PGF/TikZ, amsmath, and T1 Computer Modern fonts, and ensure that `pdflatex` is on the system path.

```sh
python -m pip install -r requirements.txt
python numerics/plot_figures.py
```

The second command reads the supplied tables and creates four vector PDFs in `figures/`. It skips the full numerical sweeps.

## Recompute all results

The scripts run deterministic calculations. Run them in the order below in a fresh copy if you wish to keep the supplied CSV files unchanged. The full calculation includes fine spatial meshes at low noise and can take substantially longer than redrawing the figures.

```sh
python numerics/four_state.py
python numerics/reproduce.py
python numerics/four_state_transfer.py
python numerics/cross_prediction.py
python numerics/matched_mfpt.py
python numerics/matched_mfpt_collocation.py
```

| Result | Calculation | Tables in `numerics/` |
| --- | --- | --- |
| Figure 1 | Four force states, two orderings and their reversals | `four_state.csv` |
| Figure 2 | Traps with matched endpoint forces and a scan of threshold forces | `same_endpoint.csv`, `endpoint_collapse.csv`, `endpoint_theory.csv` |
| Figure 3 and Table S1 | Thresholds near and beyond the barrier top | `thresholds.csv`, `saddle_layer.csv`, `saddle_intercept.csv` |
| Figure 4 | Prediction across traps for three and four force states | `cross_prediction.csv`, `four_state_transfer.csv` |
| Additional checks | Reversing the cycle and varying drive parameters | `orientation_checks.csv`, `drive_scan.csv` |
| Table S2 | Mean first-passage times and right-exit probabilities | `matched_mfpt.csv` |

`cross_prediction.py` reads the output of `four_state_transfer.py` for Figure 4. The final script independently solves the continuum boundary-value problem by adaptive collocation and prints the relative differences from Table S2. Small differences in floating-point results can arise across platforms.
