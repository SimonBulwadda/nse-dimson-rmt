"""
What a correlation correction should buy: accurate RISK FORECASTS at the horizons
investors hold for (a week, a month), not lower realised daily volatility.

Out-of-sample design: estimate on the previous 500 days, forecast the next 21 days,
roll forward 21 days (35 periods, 735 days). Two daily covariance forecasts:
  raw     sample covariance of daily log returns
  Dimson  agreed adaptive Dimson long-run covariance, sd_i sd_j D_ij (D before
          normalisation, made valid by eigenvalue clipping when needed)
Forecast for an h-day return: h * w' Sigma w. Realised: non-overlapping h-day sums
of the portfolio's daily log returns inside each holding period (h = 1, 5, 21).

Bias statistic (Connor, Goldberg & Korajczyk 2010, Portfolio Risk Analysis, ch. 7;
the MSCI Barra standard): b = sqrt(mean(z^2)), z = realised / forecast st. dev.
b = 1 is a perfect forecast; b > 1 means risk was UNDER-forecast. With n
observations, b is roughly within 1 +/- 1.96/sqrt(2n) if the forecast is right.

Portfolios: equal weight; 500 random long-only portfolios (Dirichlet(1) weights,
fixed); and minimum-variance portfolios built from each matrix after Ledoit-Wolf
(2004) shrinkage, each judged by its own forecast.
Also reported: diversification ratio forecast vs realised for equal weight
(Choueifaty & Coignard 2008), i.e. how much risk diversification really removes.

Run from repo root: python diagnostics/oos_risk_forecast.py [paper|corrected]
"""
import contextlib
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import load_panel  # noqa: E402
from streak_lag_analysis import dimson_general  # noqa: E402
from rerun_paper_results import CUTOFF, quiet_mask  # noqa: E402
from robustness_checks import build_panel, gmv, lw_shrink, panel_arrays, standardise, windows_cap  # noqa: E402

DATA = sys.argv[1] if len(sys.argv) > 1 else "corrected"
OUT = Path(__file__).resolve().parent / f"oos_risk_forecast_{DATA}_output.txt"
EST, HOLD = 500, 21
N_RAND = 500
SEED = 2028


def psd(S, floor=1e-6):
    w, V = np.linalg.eigh(S)
    return (V * np.maximum(w, floor * w.max())) @ V.T


def main():
    rng = np.random.default_rng(SEED)
    df = load_panel() if DATA == "paper" else build_panel(0.80)
    log_r, vol = panel_arrays(df)
    L, V = log_r.values, vol.values
    T, N = L.shape
    W_rand = rng.dirichlet(np.ones(N), size=N_RAND)
    W_eq = np.ones(N) / N
    horizons = (1, 5, 21)
    z = {k: {h: [] for h in horizons} for k in ("eq_raw", "eq_dim", "rand_raw", "rand_dim",
                                                 "gmv_raw_own", "gmv_dim_own")}
    dr = {"forecast_raw": [], "forecast_dim": [], "real_d1": [], "real_d21": []}
    for s in range(EST, T - HOLD + 1, HOLD):
        Le, Ve = L[s - EST: s], V[s - EST: s]
        sd = Le.std(0, ddof=1)
        Xe = standardise(Le)
        S_raw = np.cov(Le.T)
        D = dimson_general(Xe, windows_cap(quiet_mask(Ve, CUTOFF), 3))
        S_dim = psd(np.outer(sd, sd) * D)
        # GMV after Ledoit-Wolf shrinkage of each correlation matrix
        delta = lw_shrink(Xe)
        Cr = np.corrcoef(Xe.T)
        dd = np.sqrt(np.diag(D))
        Cd = D / np.outer(dd, dd)
        sd_dim = sd * dd
        w_gr = gmv(np.outer(sd, sd) * ((1 - delta) * Cr + delta * np.eye(N)))
        w_gd = gmv(psd(np.outer(sd_dim, sd_dim) * ((1 - delta) * Cd + delta * np.eye(N))))
        fut = L[s: s + HOLD]
        for h in horizons:
            blocks = fut[: (HOLD // h) * h].reshape(HOLD // h, h, N).sum(1)  # h-day returns
            for key, w, S in (("eq_raw", W_eq, S_raw), ("eq_dim", W_eq, S_dim),
                              ("gmv_raw_own", w_gr, S_raw), ("gmv_dim_own", w_gd, S_dim)):
                z[key][h].append(blocks @ w / np.sqrt(h * w @ S @ w))
            for key, S in (("rand_raw", S_raw), ("rand_dim", S_dim)):
                sig = np.sqrt(h * np.einsum("ki,ij,kj->k", W_rand, S, W_rand))
                z[key][h].append((blocks @ W_rand.T) / sig)  # (n_blocks, N_RAND)
        # diversification ratio for equal weight: sum(w sd) / portfolio sd
        for key, S in (("forecast_raw", S_raw), ("forecast_dim", S_dim)):
            dr[key].append((W_eq @ np.sqrt(np.diag(S))) / np.sqrt(W_eq @ S @ W_eq))
    # realised diversification ratio over the whole out-of-sample period, daily and monthly
    oos = L[EST: EST + ((T - EST) // HOLD) * HOLD]
    for h, key in ((1, "real_d1"), (21, "real_d21")):
        R = oos.reshape(-1, h, N).sum(1)
        S = np.cov(R.T)
        dr[key] = (W_eq @ np.sqrt(np.diag(S))) / np.sqrt(W_eq @ S @ W_eq)

    n_per = len(z["eq_raw"][1])
    print(f"DATA: {DATA}. Out-of-sample periods: {n_per} x {HOLD} days; estimation window {EST} days.")
    print("Bias statistic b = sqrt(mean z^2): 1 = right; above 1 = risk under-forecast; below 1 = over-forecast.\n")
    rows = {}
    for h in horizons:
        n_obs = n_per * (HOLD // h)
        band = 1.96 / np.sqrt(2 * n_obs)
        r = {"observations": n_obs, "95% band": f"{1 - band:.2f}-{1 + band:.2f}"}
        for key, lab in (("eq_raw", "equal weight, raw"), ("eq_dim", "equal weight, Dimson"),
                         ("gmv_raw_own", "min-variance (raw), raw forecast"),
                         ("gmv_dim_own", "min-variance (Dimson), Dimson forecast")):
            zz = np.concatenate([np.atleast_1d(a) for a in z[key][h]])
            r[lab] = round(float(np.sqrt(np.mean(zz ** 2))), 3)
        for key, lab in (("rand_raw", "random portfolios, raw"), ("rand_dim", "random portfolios, Dimson")):
            Z = np.vstack(z[key][h])  # (n_obs, N_RAND)
            b = np.sqrt(np.mean(Z ** 2, axis=0))
            r[lab + ": median b"] = round(float(np.median(b)), 3)
            r[lab + ": share inside band"] = f"{np.mean(np.abs(b - 1) <= band):.0%}"
        rows[{1: "daily", 5: "weekly", 21: "monthly"}[h]] = r
    print(pd.DataFrame(rows).to_string())
    print("\nDiversification ratio, equal-weight portfolio (higher = more risk removed by diversifying):")
    print(f"  forecast from raw (mean over periods):    {np.mean(dr['forecast_raw']):.3f}")
    print(f"  forecast from Dimson (mean over periods): {np.mean(dr['forecast_dim']):.3f}")
    print(f"  realised, daily returns:                  {dr['real_d1']:.3f}")
    print(f"  realised, monthly (21-day) returns:       {dr['real_d21']:.3f}")


if __name__ == "__main__":
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main()
    OUT.write_text(buf.getvalue())
    print(buf.getvalue())
