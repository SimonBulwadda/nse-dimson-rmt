# Dimson-Adjusted Random Matrix Spectral Decomposition in Frontier Equity Markets: Evidence from the Nairobi Securities Exchange

Code, data and figures for the revised paper "Dimson-Adjusted Random Matrix Spectral Decomposition in Frontier Equity Markets: Evidence from the Nairobi Securities Exchange" (Bulwadda Simon and Kamami Wanjiru, ISBAT University).

The study compares a raw Pearson correlation matrix with an adaptive, volume-conditioned Dimson matrix, built from daily NSE Day Prices (the day's volume-weighted average price) of 32 stocks, 2021 to 2025 (1,235 trading days).

## Method in brief

- **Quiet day:** a stock trades less than 10% of its median daily volume.
- **Adaptive look-back:** after a normal day a return is paired with 1 lag. After 1 quiet day it gets 2 lags, and after 2 or more it gets 3, never more. The 3-day cap rests on a reaction-speed test: 99% of stocks respond to a large market move within 3 days.
- **Normalisation:** the lead-lag matrix is scaled by each stock's long-run variance. This cancels the false next-day echo that averaged (VWAP) prices create.
- **Factor count:** Onatski (2010) and Ahn and Horenstein (2013). Marchenko-Pastur edges are reported as a descriptive benchmark only, under both noise-variance conventions.
- **Checks:** block bootstrap stability, random-placement benchmark, fake-data recovery with known answers, sub-periods, rolling windows, stock-filter and volume cut-offs, look-back caps, and risk forecasts on unseen data.

## Files

- `NSE_data_all_stocks_2021.csv` to `NSE_data_all_stocks_2025.csv`: annual daily price files.
- `NSE_master_cleaned.csv`: cleaned panel, built by `main.ipynb`. The bonus-issue adjustments for IMH and KNRE are applied once, and I&M's real 21 Aug 2024 move is kept.
- `C_raw_matrix.csv`, `C_dimson_matrix.csv`: final raw and Dimson correlation matrices.
- `main.ipynb`: data cleaning.
- `diagnostics/`: all analysis scripts (see below).
- `results/`: the text and CSV output of every script.
- `figures/`: the three figures in the paper.

## How to reproduce

Install the requirements with `pip install -r requirements.txt`. Run everything from the repository root.

1. `main.ipynb`, cell 1: rebuilds `NSE_master_cleaned.csv`. Optional, because the cleaned file is included.
2. `python diagnostics/paper_results.py`: headline numbers, full spectra, factors 1 and 2, overlaps, volume cut-off robustness with the random-days benchmark, and both matrices.
3. `python diagnostics/fig1_full_spectrum.py` and `python diagnostics/final_figures.py`: Figures 1 to 3.
4. Supporting analyses, in any order:

| Script | What it backs in the paper |
|---|---|
| `streak_lag_analysis.py` | Reaction-speed test behind the 3-day cap |
| `volume_quiet_rerun.py` | Volume-defined quiet days: catch-up check and random-days benchmark by quiet-day definition |
| `averaging_simulation.py` | Why the long-run normalisation is used (VWAP averaging simulation) |
| `factor_count_standard.py` | Onatski and Ahn-Horenstein counts, bootstrap stability, fake-data accuracy (`--real-only` for the real data only) |
| `fairness_nontrading_sim.py`, `recovery_check.py` | Fake data with delayed trading: how each count rule and each matrix performs |
| `robustness_checks.py` | Appendix robustness table: years, halves, rolling windows, stock filters, random subsets, look-back caps |
| `horizon_correlation_check.py`, `oos_risk_forecast.py` | Diversification and risk-forecast results |
| `audit_checks.py` | Factor overlaps, factors 1 and 2 against observable characteristics, benchmark table, placebo, dividend check, delay link |

`diagnostics/common.py` holds the shared estimator code. The fake-data simulations use many draws and take up to about 35 minutes on 4 cores. Set `OMP_NUM_THREADS=1` when running them.

## Data source and credit

Raw price data come from the Wanjawa Mendeley Data repository:

- 2021: doi 10.17632/97hkwn5y3x.4
- 2022: doi 10.17632/jmcdmnyh2s.2
- 2023 to 2024: doi 10.17632/ss5pfw8xnk.2
- 2025: doi 10.17632/2b63rx67xt.2

Please cite the original datasets if you reuse them.

## Paper

Link to be added once the revised preprint is posted.
