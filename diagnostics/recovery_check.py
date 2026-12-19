"""
Quick check behind the fairness simulation: does the Dimson matrix point to the
true market factor more accurately than the raw matrix when stocks trade
non-synchronously? No permutations, so many data sets are cheap.
Non-trading model as in fairness_nontrading_sim.py (Lo & MacKinlay 1990).
Estimators: raw, plain 1-lag Dimson (normalised), adaptive Dimson (#6).
Measures: |cos| of top eigenvector with true market loadings; mean pairwise
correlation vs the true (synchronous) mean correlation.
Run from repo root: python diagnostics/recovery_check.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import eig_desc, normalise, upper  # noqa: E402
from streak_lag_analysis import dimson_general  # noqa: E402
from stress_test_adaptive import windows  # noqa: E402

def run(rng, plo, phi, bl, bh, T=1235, N=32):
    f = rng.standard_normal(T); b = rng.uniform(bl, bh, N)
    vol = np.exp(np.cumsum(rng.standard_normal(T)) * 0.05)
    R = (np.outer(f, b) + rng.standard_t(4, (T, N)) / np.sqrt(2)) * (vol / vol.mean())[:, None]
    true_c = upper(np.corrcoef(R.T)).mean()
    p = np.zeros(N); p[16:] = rng.uniform(plo, phi, N - 16)
    trade = rng.random((T, N)) >= p; trade[0] = True
    obs = np.zeros_like(R); acc = np.zeros(N)
    for t in range(T):
        acc += R[t]; obs[t] = np.where(trade[t], acc, 0.0); acc = np.where(trade[t], 0.0, acc)
    X = (obs - obs.mean(0)) / obs.std(0, ddof=1)
    ones = np.ones_like(X)
    mats = {"raw": np.corrcoef(X.T), "Dimson 1-lag": normalise(dimson_general(X, {1: ones})),
            "adaptive #6": normalise(dimson_general(X, windows(~trade)))}
    bm = b / np.linalg.norm(b)
    out = {}
    for k, C in mats.items():
        ev, U = eig_desc(C)
        out[k] = (abs(U[:, 0] @ bm), upper(C).mean() / true_c)
    return out

rng = np.random.default_rng(11)
rows = []
for plo, phi in ((0.1, 0.5), (0.3, 0.8)):
    for bl, bh in ((0.1, 0.3), (0.3, 0.7)):
        res = [run(rng, plo, phi, bl, bh) for _ in range(200)]
        for k in res[0]:
            rows.append(dict(nontrade=f"{plo}-{phi}", market=f"{bl}-{bh}", estimator=k,
                             market_cos=np.mean([r[k][0] for r in res]).round(3),
                             mean_corr_vs_true=np.mean([r[k][1] for r in res]).round(3)))
out = pd.DataFrame(rows).to_string(index=False)
(Path(__file__).resolve().parent / "recovery_check_output.txt").write_text(out)
print(out)
