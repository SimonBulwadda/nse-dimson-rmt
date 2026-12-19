"""
Fairness check for the factor-count rules: fake data WITH non-synchronous
trading, so the Dimson correction has something real to fix.

Model (Lo & MacKinlay 1990 non-trading model): true returns = factors + fat-tailed
noise, with calm and turbulent periods shared by all stocks. Half the stocks are
illiquid: each day they fail to trade with probability p_i (0.1 to 0.5). On a
non-trading day the observed return is 0 and volume is 0; the missed return is
added to the next trading day. Quiet days for the adaptive Dimson = non-trading
days (volume 0), as in the agreed estimator.

Case A: market factor only (truth 1). Case B: market + 2 weak sector factors on
8 stocks each, one sector in the illiquid half (truth 3).

For raw and for Dimson, every rule is applied identically:
MP1, MPadj, SHIFT (paper's test), FLIP (sequential sign-flip), ED (Onatski 2010),
ER (Ahn & Horenstein 2013, k >= 1). Also reported: how well each matrix recovers
the true market loadings and the true factor space (1 = perfect).

100 fake data sets per case; 1,000 draws for SHIFT and FLIP.
Run from repo root: python diagnostics/fairness_nontrading_sim.py
"""
import io
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker; avoids oversubscription
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from contextlib import redirect_stdout
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import eig_desc, mp_edges  # noqa: E402
from factor_count_standard import (RMAX, ahn_horenstein_er, corr, flip_steps, onatski_ed,  # noqa: E402
                                   seq_count, shift_pvals)

OUT = Path(__file__).resolve().parents[1] / "results" / "fairness_nontrading_sim_output.txt"
N_SIM = 100
N_DRAW = 1000
SEED = 1990


def make_data(rng, truth, T=1235, N=32):
    f = rng.standard_normal(T)
    b = rng.uniform(0.1, 0.3, N)  # NSE-like market strength
    vol = np.exp(np.cumsum(rng.standard_normal(T)) * 0.05)
    R = np.outer(f, b) + rng.standard_t(4, (T, N)) / np.sqrt(2)
    L = np.column_stack([b])
    if truth == 3:
        g = rng.standard_normal((T, 2))
        Ls = np.zeros((N, 2))
        Ls[:8, 0] = 0.3       # liquid sector
        Ls[16:24, 1] = 0.3    # illiquid sector
        R = R + g @ Ls.T
        L = np.column_stack([b, Ls])
    R = R * (vol / vol.mean())[:, None]
    p = np.zeros(N)
    p[16:] = rng.uniform(0.1, 0.5, N - 16)
    trade = rng.random((T, N)) >= p
    trade[0] = True
    obs = np.zeros_like(R)
    acc = np.zeros(N)
    for t in range(T):
        acc += R[t]
        obs[t] = np.where(trade[t], acc, 0.0)
        acc = np.where(trade[t], 0.0, acc)
    X = (obs - obs.mean(0)) / obs.std(0, ddof=1)
    return X, ~trade, L


def recovery(U, L):
    """Market: |cos| between top eigenvector and true market loadings.
    Space: smallest principal cosine between top-k eigenvectors and true loading space."""
    bm = L[:, 0] / np.linalg.norm(L[:, 0])
    mk = abs(U[:, 0] @ bm)
    Qs, _ = np.linalg.qr(L)
    k = L.shape[1]
    sp = np.linalg.svd(Qs.T @ U[:, :k], compute_uv=False).min()
    return mk, sp


def one(args):
    seed, truth = args
    rng = np.random.default_rng(seed)
    X, Q, L = make_data(rng, truth)
    T, N = X.shape
    q = T / N
    _, l1 = mp_edges(1.0, q)
    out = {}
    for label, dimson in (("raw", False), ("Dimson", True)):
        ev, U = eig_desc(corr(X, Q, dimson))
        sp = shift_pvals(X, Q, dimson, ev, rng, n=N_DRAW)
        fs = flip_steps(X, Q, dimson, rng, n=N_DRAW, maxk=6, stop=True)
        mk, ss = recovery(U, L)
        out[label] = {
            "MP1 (paper)": int((ev > l1).sum()),
            "MPadj": int((ev > mp_edges(1 - ev[0] / N, q)[1]).sum()),
            "SHIFT (paper's test)": int(sum((sp[r] < 0.05) and (ev[r] > l1) for r in range(RMAX))),
            "FLIP": seq_count([x[2] for x in fs]),
            "ED (Onatski 2010)": onatski_ed(ev),
            "ER (Ahn-Horenstein 2013)": ahn_horenstein_er(ev, T),
            "_lambda1": ev[0],
            "_market": mk,
            "_space": ss,
        }
    return out


def main():
    print(f"FAIRNESS CHECK: fake data with non-synchronous trading; {N_SIM} data sets per case, {N_DRAW} draws")
    print("=" * 78)
    with Pool() as pool:
        for case, truth in (("A: 1 true factor", 1), ("B: 3 true factors", 3)):
            res = pool.map(one, [(SEED * 1000 + truth * 100000 + i, truth) for i in range(N_SIM)])
            rules = [r for r in res[0]["raw"] if not r.startswith("_")]
            tab = {}
            for lab in ("raw", "Dimson"):
                tab[lab] = {r: f"right {np.mean([o[lab][r] == truth for o in res]):.0%}, mean {np.mean([o[lab][r] for o in res]):.1f}"
                            for r in rules}
                tab[lab]["lambda_1 (mean)"] = f"{np.mean([o[lab]['_lambda1'] for o in res]):.2f}"
                tab[lab]["market factor recovered (1 = perfect)"] = f"{np.mean([o[lab]['_market'] for o in res]):.3f}"
                tab[lab]["true factor space recovered (1 = perfect)"] = f"{np.mean([o[lab]['_space'] for o in res]):.3f}"
            print(f"\n{case}")
            print(pd.DataFrame(tab).to_string())


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    OUT.write_text(buf.getvalue())
    print(buf.getvalue())
