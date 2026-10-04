# Dimson-Adjusted Random Matrix Spectral Decomposition in Frontier Equity Markets: Evidence from the Nairobi Securities Exchange

Code, data and figures for the paper "Dimson-Adjusted Random Matrix Spectral Decomposition in Frontier Equity Markets: Evidence from the Nairobi Securities Exchange" (Bulwadda Simon and Kamami Wanjiru, ISBAT University).

The study builds a raw Pearson correlation matrix and a Dimson lead-lag adjusted matrix (conditioned by a streak-based T+3 settlement indicator) from daily closing prices of 32 NSE stocks (2021 to 2025, 1,235 trading days). It compares both against the Marchenko-Pastur noise boundary, tests the signal eigenvalues with a circular-shift permutation test, and examines eigenvector loadings.

## Files

- `NSE_data_all_stocks_2021.csv` to `NSE_data_all_stocks_2025.csv`: annual daily price files
- `NSE_master_cleaned.csv`: the cleaned master panel used in the analysis
- `C_raw_matrix.csv`: raw Pearson correlation matrix
- `C_dimson_matrix.csv`: Dimson-adjusted correlation matrix
- `C_dimson_adaptive_matrix.csv`: streak-conditioned variant
- `permutation_test_results.json`: permutation test output (2,000 permutations)
- `*.ipynb`: analysis notebooks (cleaning and returns, matrix construction and eigenvalue analysis, statistical tests)
- `*.png`: figures used in the paper (eigenvalue spectra, factor loadings, heatmap, illiquidity vs correction scatter, permutation test)

## Requirements

Python 3 with numpy, pandas, scipy, matplotlib and Jupyter. A `requirements.txt` is included.

## How to reproduce

Open the notebooks in Jupyter and run them in this order: data cleaning and returns, matrix construction and eigenvalue analysis, then the statistical tests. The cleaned panel and matrices are also provided as CSV files, so you can start from any stage.

## Data source and credit

Raw price data come from the Wanjawa Mendeley Data repository:

- 2021: doi 10.17632/97hkwn5y3x.5
- 2022: doi 10.17632/jmcdmnyh2s.2
- 2023 to 2024: doi 10.17632/ss5pfw8xnk.1
- 2025: doi 10.17632/2b63rx67xt.1

Please cite the original datasets if you reuse them.

## Paper

Link to be added once the preprint is posted on SSRN.