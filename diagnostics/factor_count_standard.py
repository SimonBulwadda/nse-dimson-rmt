"""
Problem 3, follow-up: standard, citable factor-count rules and a rank-by-rank
breakdown of the raw and Dimson (#6) spectra, at standard sizes.

Rules
  MP1      Marchenko-Pastur edge with sigma^2 = 1 (the paper).
  MPadj    MP edge with sigma^2 = 1 - lambda_1/N (Laloux et al. 1999; Plerou et al. 2002).
  SHIFT    The paper's circular-shift test, rank by rank, 2,000 draws, p < 0.05.
  FLIP     Sequential sign-flip test: signflip parallel analysis (Hong, Sheng &
           Dobriban 2020, arXiv:2012.02985) with flips in 20-day blocks as in the
           dependent wild bootstrap (Shao 2010, JASA 105:218-235) and one factor
           removed at each step as in parallel analysis with deflation (Buja &
           Eyuboglu 1992, MBR 27:509-540). 1,000 draws per step, p < 0.05.
  ED       Onatski (2010, REStat 92:1004-1016) edge-distribution estimator,
           rmax = 8. Built for factors with correlated idiosyncratic noise.
  ER       Ahn & Horenstein (2013, Econometrica 81:1203-1227) eigenvalue ratio,
           kmax = 8, k >= 1 (their mock eigenvalue gives 0 for every matrix here).

Breakdown table: for ranks 1-8 of raw and Dimson, the eigenvalue, both MP edges,
SHIFT p, FLIP step p and its 95% null line, bootstrap eigenvector match
(500 moving-block resamples, 20-day blocks) and first-half vs second-half match.

Simulation: 100 fake data sets per case, 1,000 draws for SHIFT and FLIP.

Run from repo root: python diagnostics/factor_count_standard.py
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
from referee_diagnostics import build_returns, eig_desc, load_panel, mp_edges, normalise  # noqa: E402
from rerun_paper_results import CUTOFF, quiet_mask  # noqa: E402
from signal_count_stability import block_flip, sc_raw, shift  # noqa: E402

OUT = Path(__file__).resolve().parent / ("factor_count_standard_real_output.txt" if "--real-only" in sys.argv
                                         else "factor_count_standard_output.txt")
N_SHIFT = 2000
N_FLIP = 1000
N_BOOT = 500
BLOCK = 20
N_SIM = 100
RMAX = 8
SEED = 2026


# ------------------------------------------------------------------ builders
def build(X, Q, dimson):
    if dimson:
        return sc_raw(X, Q)
    return X.T @ X / (X.shape[0] - 1)


def corr(X, Q, dimson):
    return normalise(build(X, Q, dimson))


# ------------------------------------------------------------------ rules
def onatski_ed(ev, rmax=RMAX, max_iter=50):
    j = rmax + 1
    K = 0
    for _ in range(max_iter):
        y = ev[j - 1: j + 4]
        x = (np.arange(j - 1, j + 4)) ** (2 / 3)
        beta = np.polyfit(x, y, 1)[0]
        delta = 2 * abs(beta)
        gaps = ev[:rmax] - ev[1: rmax + 1]
        idx = np.where(gaps >= delta)[0]
        K_new = int(idx.max() + 1) if idx.size else 0
        if K_new + 1 == j:
            return K_new
        j = K_new + 1
        K = K_new
    return K


def ahn_horenstein_er(ev, T, kmax=RMAX):
    """k >= 1. With the mock eigenvalue (sum/ln(min(N,T)) = 9.2 here) the rule
    returns 0 for every matrix in this paper, so it is reported for k >= 1."""
    ratios = ev[:kmax] / ev[1:kmax + 1]
    return int(np.argmax(ratios)) + 1


def shift_pvals(X, Q, dimson, ev, rng, n=N_SHIFT, ranks=RMAX):
    T, N = X.shape
    null = np.zeros((n, ranks))
    for p in range(n):
        sh = rng.integers(1, T, size=N)
        null[p] = eig_desc(corr(shift(X, sh), shift(Q, sh), dimson))[0][:ranks]
    return np.array([np.mean(null[:, r] >= ev[r]) for r in range(ranks)])


def flip_steps(X, Q, dimson, rng, n=N_FLIP, maxk=RMAX, stop=False):
    D = build(X, Q, dimson)
    N = X.shape[1]
    U = eig_desc(normalise(D))[1]
    Y = X / np.sqrt(np.diag(D))
    out = []
    for k in range(1, maxk + 1):
        P = np.eye(N) - U[:, : k - 1] @ U[:, : k - 1].T
        Yr = Y @ P
        obs = eig_desc(P @ build(Yr, Q, dimson) @ P)[0][0]
        nl = np.array([eig_desc(P @ build(block_flip(Yr, rng) @ P, Q, dimson) @ P)[0][0] for _ in range(n)])
        out.append((obs, float(np.percentile(nl, 95)), float(np.mean(nl >= obs))))
        if stop and out[-1][2] >= 0.05:
            break  # sequential rule stops at the first failure
    return out


def seq_count(pvals, alpha=0.05):
    c = 0
    for p in pvals:
        if p < alpha:
            c += 1
        else:
            break
    return c


# ------------------------------------------------------------------ simulation
def sim_one(args):
    seed, truth = args
    rng = np.random.default_rng(seed)
    T, N = 1235, 32
    q = T / N
    f = rng.standard_normal(T)
    b = rng.uniform(0.1, 0.3, N)  # market strength close to the NSE (raw lambda_1 about 2)
    vol = np.exp(np.cumsum(rng.standard_normal(T)) * 0.05)
    Z = np.outer(f, b) + rng.standard_t(4, (T, N)) / np.sqrt(2)
    if truth == 3:
        g = rng.standard_normal((T, 2))
        L = np.zeros((N, 2))
        L[:8, 0] = 0.3
        L[8:16, 1] = 0.3
        Z = Z + g @ L.T
    Z = Z * (vol / vol.mean())[:, None]
    Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
    Q0 = np.zeros((T, N), bool)
    e = eig_desc(corr(Z, Q0, True))[0]
    _, l1 = mp_edges(1.0, q)
    sp = shift_pvals(Z, Q0, True, e, rng)
    fs = flip_steps(Z, Q0, True, rng, maxk=6, stop=True)
    return {
        "MP1 (paper)": int((e > l1).sum()),
        "MPadj": int((e > mp_edges(1 - e[0] / N, q)[1]).sum()),
        "SHIFT (paper's test)": int(sum((sp[r] < 0.05) and (e[r] > l1) for r in range(RMAX))),
        "FLIP": seq_count([x[2] for x in fs]),
        "ED (Onatski 2010)": onatski_ed(e),
        "ER (Ahn-Horenstein 2013)": ahn_horenstein_er(e, T),
    }


# ------------------------------------------------------------------ main
def main():
    df = load_panel()
    _, _, std_r = build_returns(df)
    T, N = std_r.shape
    q = T / N
    X = std_r.values
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index).values
    QM = quiet_mask(vol, CUTOFF)
    rng = np.random.default_rng(SEED)
    _, l1 = mp_edges(1.0, q)

    table = {}
    counts = {}
    for label, dimson in (("raw", False), ("Dimson #6", True)):
        C = corr(X, QM, dimson)
        ev, U = eig_desc(C)
        ladj = mp_edges(1 - ev[0] / N, q)[1]
        sp = shift_pvals(X, QM, dimson, ev, rng)
        fs = flip_steps(X, QM, dimson, rng)
        nb = int(np.ceil(T / BLOCK))
        ov = np.zeros((N_BOOT, RMAX))
        for b in range(N_BOOT):
            st = rng.integers(0, T - BLOCK + 1, size=nb)
            idx = np.concatenate([np.arange(s, s + BLOCK) for s in st])[:T]
            Vb = eig_desc(corr(X[idx], QM[idx], dimson))[1]
            ov[b] = np.abs(np.sum(U[:, :RMAX] * Vb[:, :RMAX], axis=0))
        h = T // 2
        Uh = []
        for a, z in ((0, h), (h, T)):
            Xh = X[a:z]
            Xh = (Xh - Xh.mean(0)) / Xh.std(0, ddof=1)
            Uh.append(eig_desc(corr(Xh, QM[a:z], dimson))[1])
        table[label] = pd.DataFrame({
            "eigenvalue": ev[:RMAX].round(3),
            "> MP1 1.348": ev[:RMAX] > l1,
            f"> MPadj {ladj:.3f}": ev[:RMAX] > ladj,
            "SHIFT p": sp.round(3),
            "FLIP: left after removing earlier": [round(x[0], 3) for x in fs],
            "FLIP: 95% random line": [round(x[1], 3) for x in fs],
            "FLIP p": [round(x[2], 3) for x in fs],
            "boot match median": np.median(ov, 0).round(2),
            "half1 vs half2": [round(abs(Uh[0][:, k] @ Uh[1][:, k]), 2) for k in range(RMAX)],
        }, index=range(1, RMAX + 1))
        counts[label] = {
            "MP1 (paper)": int((ev > l1).sum()),
            "MPadj": int((ev > ladj).sum()),
            "SHIFT (paper's test), p<0.05 and above MP1": int(sum((sp[r] < 0.05) and (ev[r] > l1) for r in range(RMAX))),
            "FLIP, sequential": seq_count([x[2] for x in fs]),
            "ED (Onatski 2010)": onatski_ed(ev),
            "ER (Ahn-Horenstein 2013)": ahn_horenstein_er(ev, T),
            "stable factors (boot match median >= 0.8)": int((np.median(ov, 0) >= 0.8).sum()),
        }

    print("=" * 78)
    print("RANK-BY-RANK BREAKDOWN")
    print(f"SHIFT: {N_SHIFT} circular shifts. FLIP: {N_FLIP} block sign flips per step ({BLOCK}-day blocks).")
    print(f"Bootstrap: {N_BOOT} moving-block resamples ({BLOCK}-day blocks).")
    print("=" * 78)
    for label, tab in table.items():
        print(f"\n{label}:")
        print(tab.to_string())
    print("\n" + "=" * 78)
    print("FACTOR COUNTS")
    print("=" * 78)
    print(pd.DataFrame(counts).to_string())

    print("\n" + "=" * 78)
    print(f"SIMULATION: {N_SIM} fake data sets per case, {N_SHIFT} shifts and {N_FLIP} flips per step")
    print("Fat tails (t, 4 d.o.f.), calm and turbulent periods shared by all stocks, a market factor;")
    print("market loadings 0.1-0.3 (NSE-like strength); case B adds two weak sector factors (loading 0.3 on 8 stocks each). Estimator: Dimson.")
    print("=" * 78)
    if "--real-only" in sys.argv:
        print("(simulation skipped: --real-only; simulations do not use the NSE data)")
        return
    res = {}
    with Pool() as pool:
        for case, truth in (("A: 1 true factor", 1), ("B: 3 true factors", 3)):
            out = pool.map(sim_one, [(SEED * 1000 + truth * 100000 + i, truth) for i in range(N_SIM)])
            res[case] = {r: f"right {np.mean([o[r] == truth for o in out]):.0%}, mean {np.mean([o[r] for o in out]):.1f}"
                         for r in out[0]}
    print(pd.DataFrame(res).to_string())


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    OUT.write_text(buf.getvalue())
    print(buf.getvalue())
