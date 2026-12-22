"""
Main results of the revised paper with the agreed estimator (revision log #3, #4, #6, #8, #12, #16).

Raw Pearson matrix vs adaptive, volume-conditioned Dimson matrix (quiet day = volume below 10%
of the stock's median; look-back up to 3 days; long-run normalisation). Factor counts use the
Onatski (2010) and Ahn-Horenstein (2013) tests; Marchenko-Pastur edges are reported as a
descriptive benchmark only, under both sigma^2 conventions.

Outputs:
  C_raw_matrix.csv, C_dimson_matrix.csv   (repository root)
  results/paper_results.txt               every number quoted in the main text
  results/robustness_cutoffs.csv          volume cut-off robustness
Run from repo root: python diagnostics/paper_results.py
"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CUTOFF, ROOT, build_returns, dimson_general, eig_desc, load_panel, mp_edges,  # noqa: E402
                    normalise, quiet_mask, upper, windows)
from factor_count_standard import ahn_horenstein_er, onatski_ed  # noqa: E402

OUTDIR = ROOT / "results"
N_RANDOM = 1000


def neff(u):
    return 1.0 / np.sum(u ** 4)


def main():
    OUTDIR.mkdir(exist_ok=True)
    df = load_panel()
    price, log_r, std_r = build_returns(df)
    X = std_r.values
    T, N = X.shape
    Q = T / N
    names = list(std_r.columns)
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index).values
    QM = quiet_mask(vol, CUTOFF)

    C_raw = np.corrcoef(X.T)
    C_dim = normalise(dimson_general(X, windows(QM)))
    pd.DataFrame(C_raw, index=names, columns=names).to_csv(ROOT / "C_raw_matrix.csv")
    pd.DataFrame(C_dim, index=names, columns=names).to_csv(ROOT / "C_dimson_matrix.csv")

    ev_r, V_r = eig_desc(C_raw)
    ev_d, V_d = eig_desc(C_dim)
    lmin1, lmax1 = mp_edges(1.0, Q)
    print(f"T = {T}, N = {N}, Q = {Q:.2f}; quiet stock-days {100*QM.mean():.2f}%; zero-return stock-days {100*(log_r.values == 0).mean():.2f}%")
    print(f"MP edges, sigma^2 = 1: {lmin1:.4f} to {lmax1:.4f}")
    rows = []
    for lab, C, ev in (("raw", C_raw, ev_r), ("Dimson", C_dim, ev_d)):
        lo2, hi2 = mp_edges(1 - ev[0] / N, Q)
        rows.append(dict(matrix=lab, lambda1=ev[0], lambda2=ev[1], min_eig=ev.min(), mean_corr=upper(C).mean(),
                         above_MP_s2_1=int((ev > lmax1).sum()), above_MP_s2_adj=int((ev > hi2).sum()),
                         MP_upper_s2_adj=hi2, ER=ahn_horenstein_er(ev, T), ED=onatski_ed(ev)))
    print(pd.DataFrame(rows).set_index("matrix").round(4).to_string())
    print(f"lambda1 change {100*(ev_d[0]/ev_r[0]-1):+.1f}%; mean correlation change {100*(upper(C_dim).mean()/upper(C_raw).mean()-1):+.0f}%")
    print(f"ranks that rise: 1-{int((ev_d > ev_r).sum())}; trace raw {np.trace(C_raw):.4f}, Dimson {np.trace(C_dim):.4f}")
    print("\nFull spectra")
    print(pd.DataFrame({"raw": ev_r, "Dimson": ev_d}, index=range(1, N + 1)).round(4).to_string())

    print("\nFactors 1-2 of the Dimson matrix (sign: mean loading positive)")
    for k in (0, 1):
        u = V_d[:, k] * np.sign(V_d[:, k].sum())
        top = np.argsort(-np.abs(u))[:8]
        print(f"  factor {k+1}: lambda {ev_d[k]:.4f}, N_eff {neff(u):.1f}; " + ", ".join(f"{names[i]} {u[i]:+.2f}" for i in top))
    O = np.abs(V_r[:, :5].T @ V_d[:, :5])
    print("  overlaps |u_raw . u_dimson|, factors 1-5: " + ", ".join(f"{O[k, k]:.2f}" for k in range(5)))

    print(f"\nVolume cut-off robustness ({CUTOFF:.0%} is the main specification)")
    # Random-days benchmark: the same number of extra look-back days per stock, placed on random
    # days (1,000 draws). Share of draws whose mean-correlation gain over 1-lag Dimson is at least
    # as large as the rule's (small = the rule picks the right days).
    rng = np.random.default_rng(7)
    C1 = normalise(dimson_general(X, {1: np.ones_like(X)}))
    m1 = upper(C1).mean()
    rob = []
    for label, c in [("no trades", 0.0), ("5%", 0.05), ("10% (main)", 0.10), ("15%", 0.15), ("20%", 0.20), ("25%", 0.25), ("50%", 0.50)]:
        Qc = (np.nan_to_num(vol, nan=0.0) == 0) if c == 0 else quiet_mask(vol, c)
        C = normalise(dimson_general(X, windows(Qc)))
        W = windows(Qc)
        ev = eig_desc(C)[0]
        gain = upper(C).mean() - m1
        pg = np.empty(N_RANDOM)
        for d in range(N_RANDOM):
            Wp = {1: np.ones_like(X), 2: np.zeros_like(X), 3: np.zeros_like(X)}
            for j in range(N):
                idx = rng.permutation(np.arange(3, T))
                Wp[2][idx[:int(W[2][:, j].sum())], j] = 1
                Wp[3][idx[:int(W[3][:, j].sum())], j] = 1
            pg[d] = upper(normalise(dimson_general(X, Wp))).mean() - m1
        rob.append(dict(cutoff=label, quiet_days_pct=100 * Qc.mean(), lambda1=ev[0], mean_corr=upper(C).mean(),
                        min_eig=ev.min(), ER=ahn_horenstein_er(ev, T), ED=onatski_ed(ev),
                        random_days_do_as_well=float(np.mean(pg >= gain))))
    rt = pd.DataFrame(rob).set_index("cutoff")
    rt.to_csv(OUTDIR / "robustness_cutoffs.csv")
    print(rt.round(4).to_string())


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    (OUTDIR / "paper_results.txt").write_text(buf.getvalue())
    print(buf.getvalue())
