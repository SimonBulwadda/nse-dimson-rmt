"""
Change #6 support: why the long-run normalisation is used.

(a) Averaged prices, no thin trading: every stock trades all day, true pairwise
    correlation 0.30. "close" = last price of the day, "average" = mean of the
    day's prices (a stand-in for a volume-weighted Day Price). 20 runs.
(b) Thin trading, no averaging: the factor simulation of stress_test_adaptive.py
    (3 true factors, non-trading matched to the panel), 100 runs, under both
    normalisations.

Run from repo root: python diagnostics/averaging_simulation.py
"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import build_returns, eig_desc, load_panel, normalise, upper  # noqa: E402
from streak_lag_analysis import dimson_general  # noqa: E402
from stress_test_adaptive import clean_norm, standardise, windows  # noqa: E402

OUT = Path(__file__).resolve().parent / "averaging_simulation_output.txt"


def part_a():
    rng = np.random.default_rng(0)
    T, N, M, rho = 1235, 32, 50, 0.3
    res = []
    for _ in range(20):
        f = rng.standard_normal((T + 1) * M)
        e = rng.standard_normal(((T + 1) * M, N))
        P = np.cumsum(np.sqrt(rho) * f[:, None] + np.sqrt(1 - rho) * e, axis=0).reshape(T + 1, M, N)
        for name, pr in (("last price (close)", P[:, -1, :]), ("daily average price", P.mean(axis=1))):
            X = standardise(np.diff(pr, axis=0))
            D = dimson_general(X, {1: np.ones_like(X)})
            res.append({"price": name, "true": rho, "raw Pearson": upper(np.corrcoef(X.T)).mean(),
                        "Dimson, plain scaling": upper(clean_norm(D)).mean(),
                        "Dimson, long-run scaling (paper)": upper(normalise(D)).mean(),
                        "lag-1 autocorrelation": np.mean([np.corrcoef(X[1:, j], X[:-1, j])[0, 1] for j in range(N)])})
    print("(a) Averaged prices, no thin trading. Mean pairwise correlation, 20 runs:")
    print(pd.DataFrame(res).groupby("price").mean().round(3).to_string())


def part_b():
    df = load_panel()
    _, log_r, _ = build_returns(df)
    T, N = log_r.shape
    zr = (log_r.values == 0).mean(0)
    rng = np.random.default_rng(2026)
    rec = []
    for _ in range(100):
        beta = np.column_stack([rng.uniform(0.3, 0.8, N),
                                np.where(np.arange(N) < N // 2, rng.uniform(0.35, 0.6, N), 0),
                                np.where(np.arange(N) >= N // 2, rng.uniform(0.15, 0.35, N), 0)])
        r = rng.standard_normal((T + 1, 3)) @ beta.T + rng.standard_normal((T + 1, N))
        L = beta @ beta.T + np.eye(N)
        Ct = L / np.sqrt(np.outer(np.diag(L), np.diag(L)))
        lt = eig_desc(Ct)[0][0]
        trades = rng.random((T + 1, N)) > np.clip(zr * 0.8, 0.02, 0.4)[None, :]
        trades[0] = True
        logp = np.cumsum(r, axis=0)
        last = logp.copy()
        for t in range(1, T + 1):
            last[t] = np.where(trades[t], logp[t], last[t - 1])
        obs = np.diff(last, axis=0)
        X = standardise(obs)
        W1 = {1: np.ones_like(X)}
        Wa = windows(obs == 0)
        for nm, nf in (("plain", clean_norm), ("long-run", normalise)):
            for est, W in (("1-lag Dimson", W1), ("streak rule", Wa)):
                C = nf(dimson_general(X, W))
                rec.append({"scaling": nm, "estimator": est, "mean_bias": upper(C).mean() - upper(Ct).mean(),
                            "rmse": np.sqrt(np.mean((upper(C) - upper(Ct)) ** 2)), "l1_error": eig_desc(C)[0][0] - lt})
        C = np.corrcoef(X.T)
        rec.append({"scaling": "-", "estimator": "raw", "mean_bias": upper(C).mean() - upper(Ct).mean(),
                    "rmse": np.sqrt(np.mean((upper(C) - upper(Ct)) ** 2)), "l1_error": eig_desc(C)[0][0] - lt})
    print("\n(b) Thin trading, no averaging (100 runs, 3 true factors):")
    print(pd.DataFrame(rec).groupby(["scaling", "estimator"]).mean().round(4).to_string())


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        part_a()
        part_b()
    OUT.write_text(buf.getvalue())
    sys.stdout.write(buf.getvalue())
