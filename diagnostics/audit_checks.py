"""
Final audit checks (revision log E11, proposal).
A. Eigenvector overlaps |u_raw . u_dimson| for the top 5 factors (rank-matched and best match).
B. Factors 1 and 2 against observable variables: sector dummies (NSE sector classification),
   liquidity (log mean daily traded value) and zero-return rate. OLS of loadings, raw and Dimson.
C. Benchmark on the real data: raw, plain 1-lag pairwise Dimson (the original paper),
   fixed 3-lag Dimson, adaptive (agreed #3/#4/#6), each with lambda1, mean corr, min eigenvalue,
   ER and ED counts.
D. Placebo for "illiquid stocks are mechanically pulled toward liquid peers" (Referee 2 #12):
   fake data where the illiquid half has NO true link to anything. Does the correction
   manufacture correlation? 100 fake data sets.
E. Returns winsorised at 1%/99% per stock (dividends and other corporate actions).
Run from repo root: python diagnostics/audit_checks.py
"""
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import build_returns, eig_desc, load_panel, normalise, upper  # noqa: E402
from streak_lag_analysis import dimson_general  # noqa: E402
from stress_test_adaptive import windows  # noqa: E402
from factor_count_standard import ahn_horenstein_er, onatski_ed  # noqa: E402
from rerun_paper_results import quiet_mask, CUTOFF  # noqa: E402

SECTOR = {
    "Banking": ["ABSA", "COOP", "DTK", "EQTY", "HFCK", "IMH", "KCB", "NCBA", "SCBK"],
    "Insurance": ["BRIT", "CIC", "KNRE", "LBTY"],
    "Energy": ["KEGN", "KPLC", "TOTL", "UMME"],
}

out = []
p = out.append


def fixed(Q, L):
    return {l: np.ones_like(Q, dtype=float) if l <= L else np.zeros_like(Q, dtype=float) for l in (1, 2, 3)}


def counts(C, T):
    ev = eig_desc(C)[0]
    return ahn_horenstein_er(ev, T), onatski_ed(ev)


def main():
    df = load_panel()
    price, log_r, std_r = build_returns(df)
    X = std_r.values
    T, N = X.shape
    names = list(std_r.columns)
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index)
    Q = quiet_mask(vol.values, CUTOFF)

    C_raw = np.corrcoef(X.T)
    mats = {
        "raw": C_raw,
        "Dimson 1-lag (old paper)": normalise(dimson_general(X, fixed(Q, 1))),
        "Dimson fixed 3-lag": normalise(dimson_general(X, fixed(Q, 3))),
        "adaptive (agreed)": normalise(dimson_general(X, windows(Q))),
    }
    C_adj = mats["adaptive (agreed)"]
    ev_r, V_r = eig_desc(C_raw)
    ev_a, V_a = eig_desc(C_adj)

    p("A. Eigenvector overlaps |u_raw . u_dimson|, top 5")
    O = np.abs(V_r[:, :5].T @ V_a[:, :5])
    p("   rank-matched: " + ", ".join(f"{O[k, k]:.2f}" for k in range(5)))
    p("   best match for each Dimson factor: " + ", ".join(
        f"F{k+1}<-raw F{int(O[:, k].argmax())+1} ({O[:, k].max():.2f})" for k in range(5)))
    p(f"   eigenvalues raw {np.round(ev_r[:5], 3).tolist()}  Dimson {np.round(ev_a[:5], 3).tolist()}")
    p(f"   gaps Dimson l2-l3 {ev_a[1]-ev_a[2]:.3f}, l3-l4 {ev_a[2]-ev_a[3]:.3f}, l4-l5 {ev_a[3]-ev_a[4]:.3f}")

    p("\nB. Factors 1-2 vs observable variables (OLS of loadings; sign fixed so mean loading > 0)")
    pr = price.reindex(std_r.index)
    tv = np.log((pr * vol).replace(0, np.nan).mean())
    zr = (log_r == 0).mean()
    Z = pd.DataFrame(index=names)
    for s, l in SECTOR.items():
        Z[s] = [1.0 if n in l else 0.0 for n in names]
    Z["log_traded_value"] = (tv[names] - tv[names].mean()).values
    Z["zero_return_rate"] = zr[names].values
    Xd = np.column_stack([np.ones(N), Z.values])
    for lab, V in (("raw", V_r), ("Dimson", V_a)):
        for k in (0, 1):
            y = V[:, k] * np.sign(V[:, k].sum())
            b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
            e = y - Xd @ b
            s2 = e @ e / (N - Xd.shape[1])
            se = np.sqrt(np.diag(s2 * np.linalg.inv(Xd.T @ Xd)))
            r2 = 1 - e @ e / ((y - y.mean()) @ (y - y.mean()))
            terms = ", ".join(f"{c} {b[i+1]:+.3f} (t {b[i+1]/se[i+1]:+.1f})" for i, c in enumerate(Z.columns))
            p(f"   {lab} F{k+1}: R2 {r2:.2f}; {terms}")
            top = np.argsort(-np.abs(y))[:6]
            p(f"      top loadings: " + ", ".join(f"{names[i]} {y[i]:+.2f}" for i in top))

    p("\nC. Benchmark on the real data")
    rows = []
    for k, C in mats.items():
        ev = eig_desc(C)[0]
        er, ed = counts(C, T)
        rows.append(dict(estimator=k, lambda1=round(ev[0], 3), mean_corr=round(upper(C).mean(), 4),
                         min_eig=round(ev.min(), 3), ER=er, ED=ed))
    p(pd.DataFrame(rows).to_string(index=False))

    for lo, hi in ((0.1, 0.3), (0.2, 0.45), (0.3, 0.6)):
        placebo(T, N, lo, hi)
    out.extend(winsor_check())
    out.extend(delay_check())
    txt = "\n".join(out)
    Path(__file__).with_name("audit_checks_output.txt").write_text(txt + "\n")
    print(txt)


def placebo(T, N, lo, hi):
    p(f"\nD. Placebo: illiquid half has NO true link; liquid half market loading {lo}-{hi} (100 fake data sets)")
    rng = np.random.default_rng(20261219)
    res = []
    for _ in range(100):
        f = rng.standard_normal(T)
        b = np.zeros(N); b[:16] = rng.uniform(lo, hi, 16)
        cv = np.exp(np.cumsum(rng.standard_normal(T)) * 0.05)
        R = (np.outer(f, b) + rng.standard_t(4, (T, N)) / np.sqrt(2)) * (cv / cv.mean())[:, None]
        pn = np.zeros(N); pn[16:] = rng.uniform(0.1, 0.5, 16)
        trade = rng.random((T, N)) >= pn; trade[0] = True
        obs = np.zeros_like(R); acc = np.zeros(N)
        for t in range(T):
            acc += R[t]; obs[t] = np.where(trade[t], acc, 0.0); acc = np.where(trade[t], 0.0, acc)
        Xs = (obs - obs.mean(0)) / obs.std(0, ddof=1)
        Qs = ~trade
        r = {}
        for lab, C in (("raw", np.corrcoef(Xs.T)), ("adaptive", normalise(dimson_general(Xs, windows(Qs))))):
            cross = C[np.ix_(range(16, 32), range(16))]
            ev, V = eig_desc(C)
            u = V[:, 0]
            r[lab + "_cross"] = cross.mean()
            r[lab + "_absmax"] = np.abs(cross).max()
            r[lab + "_illiq_share_F1"] = (u[16:] ** 2).sum()
            r[lab + "_l1"] = ev[0]
        res.append(r)
    R = pd.DataFrame(res)
    p(f"   mean corr illiquid-placebo vs liquid: raw {R.raw_cross.mean():+.4f}, adaptive {R.adaptive_cross.mean():+.4f} (true 0)")
    p(f"   largest |corr| in that block (mean over sets): raw {R.raw_absmax.mean():.3f}, adaptive {R.adaptive_absmax.mean():.3f}")
    p(f"   share of factor 1 carried by placebo stocks (true 0; a random direction gives 0.5): raw {R.raw_illiq_share_F1.mean():.3f}, adaptive {R.adaptive_illiq_share_F1.mean():.3f}")
    p(f"   lambda1: raw {R.raw_l1.mean():.2f}, adaptive {R.adaptive_l1.mean():.2f}")




def winsor_check():
    """E. Corporate actions not in the data (dividends are not adjusted): rerun with each
    stock's returns winsorised at its 1st/99th percentile, which caps ex-dividend drops and
    any remaining one-off jumps."""
    df = load_panel()
    price, log_r, std_r = build_returns(df)
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index)
    Q = quiet_mask(vol.values, CUTOFF)
    lines = ["\nE. Winsorised returns (1st/99th percentile per stock)"]
    for lab, R in (("as used", log_r.reindex(std_r.index)),
                   ("winsorised", log_r.reindex(std_r.index).clip(log_r.quantile(0.01), log_r.quantile(0.99), axis=1))):
        X = ((R - R.mean()) / R.std(ddof=1)).values
        Cr = np.corrcoef(X.T)
        Ca = normalise(dimson_general(X, windows(Q)))
        er, ed = counts(Ca, X.shape[0])
        l_r, l_a = eig_desc(Cr)[0][0], eig_desc(Ca)[0][0]
        lines.append(f"   {lab}: lambda1 raw {l_r:.3f} -> Dimson {l_a:.3f} ({100*(l_a/l_r-1):+.1f}%), "
                     f"mean corr {upper(Cr).mean():.4f} -> {upper(Ca).mean():.4f} ({100*(upper(Ca).mean()/upper(Cr).mean()-1):+.0f}%), ER {er}, ED {ed}")
    return lines




def delay_check():
    """F. What predicts the size of each stock's adjustment (replaces the r = -0.4151 test)."""
    df = load_panel()
    price, log_r, std_r = build_returns(df)
    X = std_r.values
    names = list(std_r.columns)
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index)
    Q = quiet_mask(vol.values, CUTOFF)
    Cr = np.corrcoef(X.T)
    Ca = normalise(dimson_general(X, windows(Q)))
    D = np.abs(Ca - Cr)
    np.fill_diagonal(D, np.nan)
    d = np.nanmean(D, 1)
    m = X.mean(1)
    measures = {
        "zero-return rate": (log_r == 0).mean()[names].values,
        "quiet-day share (volume < 10% of median)": Q.mean(0),
        "log mean traded value": np.log((price.reindex(std_r.index) * vol).replace(0, np.nan).mean())[names].values,
        "measured delay: corr(stock today, market yesterday)": np.array(
            [np.corrcoef(X[1:, i], m[:-1])[0, 1] for i in range(len(names))]),
    }
    lines = ["\nF. Correlation of each stock's mean |adjustment| with"]
    for k, v in measures.items():
        lines.append(f"   {k}: r = {np.corrcoef(v, d)[0, 1]:+.3f}")
    return lines


if __name__ == "__main__":
    main()
