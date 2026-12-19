"""
Missing robustness checks asked for by the referees (Referee 1: rolling windows,
more lags, out-of-sample use; Referee 2 points 8 and 10). All with the agreed
estimator (#3, #4, #6) and the agreed count rules (#8: Ahn & Horenstein 2013
eigenvalue ratio, Onatski 2010 edge distribution, rmax = 8).

A  Time windows: each calendar year, two halves, rolling 250-day windows
   (step 21 days).
B  Stock filter: trading-frequency cut-offs 0.70 to 0.90, rebuilt with the
   paper's own cleaning code (main.ipynb, cell 1); plus 500 random subsets of
   24 of the 32 stocks.
C  Lag length: plain Dimson with 1, 2, 3 and 5 lags; adaptive rule capped at
   2, 3 (agreed), 4 and 5 days.
D  Out-of-sample use: global minimum-variance portfolios rebuilt every 21 days
   from the previous 500 days, raw vs Dimson correlation (same volatilities),
   with and without Ledoit-Wolf (2004) shrinkage, against equal weights.
   Realised volatility of weekly returns (5-day sums, which non-trading biases
   far less than daily returns). Variance-ratio confidence interval from a
   circular block bootstrap of the weekly returns (blocks of 8 weeks, 2,000
   resamples), in the spirit of Ledoit & Wolf (2011).

Headline measures per sample: lambda_1 raw and Dimson, its growth; mean
pairwise correlation raw and Dimson, its growth; ER and ED counts for both;
smallest Dimson eigenvalue (validity).

Run from repo root: python diagnostics/robustness_checks.py
"""
import contextlib
import io
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import ROOT, eig_desc, load_panel, normalise, upper  # noqa: E402
from streak_lag_analysis import dimson_general  # noqa: E402
from stress_test_adaptive import streak_np  # noqa: E402
from rerun_paper_results import CUTOFF, quiet_mask  # noqa: E402
from factor_count_standard import ahn_horenstein_er, onatski_ed  # noqa: E402

OUT = Path(__file__).resolve().parent / "robustness_checks_output.txt"
SEED = 2027


# ------------------------------------------------------------------ helpers
def windows_cap(Q, cap):
    s = streak_np(Q)
    s_prev = np.vstack([np.zeros((1, s.shape[1]), int), s[:-1]])
    win = np.minimum(s_prev + 1, cap)
    return {lag: (win >= lag).astype(float) for lag in range(1, cap + 1)}


def standardise(L):
    return (L - L.mean(0)) / L.std(0, ddof=1)


def dimson_corr(X, Q, cap=3, fixed=None):
    if fixed is not None:
        W = {lag: np.ones_like(X) for lag in range(1, fixed + 1)}
    else:
        W = windows_cap(Q, cap)
    return normalise(dimson_general(X, W))


def measures(X, Q, cap=3, fixed=None, ref_u1=None):
    T = X.shape[0]
    Cr = np.corrcoef(X.T)
    Cd = dimson_corr(X, Q, cap, fixed)
    er, Ur = eig_desc(Cr)
    ed, Ud = eig_desc(Cd)
    out = dict(
        T=T, N=X.shape[1],
        l1_raw=er[0], l1_dim=ed[0], l1_growth=100 * (ed[0] / er[0] - 1),
        corr_raw=upper(Cr).mean(), corr_dim=upper(Cd).mean(),
        corr_growth=100 * (upper(Cd).mean() / upper(Cr).mean() - 1),
        ER_raw=ahn_horenstein_er(er, T), ER_dim=ahn_horenstein_er(ed, T),
        ED_raw=onatski_ed(er), ED_dim=onatski_ed(ed),
        min_eig_dim=ed[-1],
    )
    if ref_u1 is not None:
        out["F1_match_raw"] = abs(Ur[:, 0] @ ref_u1[0])
        out["F1_match_dim"] = abs(Ud[:, 0] @ ref_u1[1])
    return out


def panel_arrays(df):
    price = df.pivot(index="Date", columns="Code", values="Day Price")
    log_r = np.log(price / price.shift(1)).dropna(how="all").fillna(0)
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(log_r.index)
    return log_r, vol


def build_panel(threshold):
    """Run the paper's own cleaning code (main.ipynb cell 1) with another
    trading-frequency cut-off, without writing any file."""
    nb = json.loads((ROOT / "main.ipynb").read_text())
    src = "".join(nb["cells"][1]["source"])
    src = src.replace("TFR_THRESHOLD = 0.80", f"TFR_THRESHOLD = {threshold}")
    src = "\n".join(line for line in src.splitlines() if ".to_csv(" not in line)
    ns = {}
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, "main.ipynb[1]", "exec"), ns)
    finally:
        os.chdir(cwd)
    df = ns["master_df"].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def lw_shrink(X):
    """Ledoit & Wolf (2004) linear shrinkage of a correlation matrix towards I.
    Returns the shrinkage intensity for standardised data X."""
    T, N = X.shape
    S = X.T @ X / T
    d2 = np.sum((S - np.eye(N)) ** 2) / N
    b2 = np.mean([np.sum((np.outer(x, x) - S) ** 2) for x in X]) / (T * N)
    return min(b2, d2) / d2


def gmv(Sigma):
    w = np.linalg.solve(Sigma, np.ones(len(Sigma)))
    return w / w.sum()


def block_boot_ratio(a, b, rng, n=2000, block=8):
    """Circular block bootstrap CI for var(a)/var(b), paired."""
    T = len(a)
    nb = int(np.ceil(T / block))
    r = np.empty(n)
    for i in range(n):
        st = rng.integers(0, T, size=nb)
        idx = (st[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        r[i] = a[idx].var(ddof=1) / b[idx].var(ddof=1)
    return np.percentile(r, [2.5, 97.5])


# ------------------------------------------------------------------ main
def clip_psd(C, floor=1e-4):
    """Eigenvalue clipping and rescaling to unit diagonal (Rebonato & Jaeckel 1999)."""
    w, V = np.linalg.eigh(C)
    B = (V * np.maximum(w, floor)) @ V.T
    d = np.sqrt(np.diag(B))
    return B / np.outer(d, d)


def rmt_clip(C, T):
    """Eigenvalue clipping (Laloux et al. 2000; Bun, Bouchaud & Potters 2017): keep
    eigenvalues above the MP upper edge with sigma^2 = 1 - lambda_1/N, replace the rest
    by their average (trace kept), restore unit diagonal."""
    N = len(C)
    w, V = np.linalg.eigh(C)
    lmax = (1 - w.max() / N) * (1 + np.sqrt(N / T)) ** 2
    noise = w < lmax
    w2 = w.copy()
    w2[noise] = w[noise].mean()
    B = (V * w2) @ V.T
    d = np.sqrt(np.diag(B))
    return B / np.outer(d, d)


DATA = sys.argv[1] if len(sys.argv) > 1 else "corrected"


def main():
    rng = np.random.default_rng(SEED)
    # "paper": NSE_master_cleaned.csv as used in the paper. Its IMH (2021-05-11) and
    # KNRE (2024-06-26) prices before the bonus dates are multiplied by 0.25 instead
    # of 0.5 (the 0.5 adjustment was applied twice), leaving two false +0.69 log-return
    # jumps. "corrected": the same panel rebuilt once with main.ipynb cell 1.
    df = load_panel() if DATA == "paper" else build_panel(0.80)
    print(f"DATA: {DATA}")
    log_r, vol = panel_arrays(df)
    dates = log_r.index
    L = log_r.values
    V = vol.values
    X = standardise(L)
    Q = quiet_mask(V, CUTOFF)
    T, N = X.shape
    full = measures(X, Q)
    U1 = (eig_desc(np.corrcoef(X.T))[1][:, 0], eig_desc(dimson_corr(X, Q))[1][:, 0])
    cols = ["T", "N", "l1_raw", "l1_dim", "l1_growth", "corr_raw", "corr_dim", "corr_growth",
            "ER_raw", "ER_dim", "ED_raw", "ED_dim", "min_eig_dim"]
    fmt = lambda d: pd.DataFrame(d).T.round(3)  # noqa: E731

    big = np.abs(np.expm1(L)) > 0.30
    print("One-day moves above 30% left in the panel (to confirm as real price moves):")
    for i, j in zip(*np.where(big)):
        print(f"  {dates[i].date()} {log_r.columns[j]} log return {L[i, j]:+.3f}")
    print("\nFULL SAMPLE (agreed estimator)")
    print(fmt({"full": full})[cols].to_string())

    # ---------------------------------------------------------- A: windows
    print("\n" + "=" * 78)
    print("A. TIME WINDOWS (returns re-standardised and quiet days re-defined inside each window)")
    print("=" * 78)
    rows = {}
    for y in range(2021, 2026):
        m = dates.year == y
        rows[str(y)] = measures(standardise(L[m]), quiet_mask(V[m], CUTOFF), ref_u1=U1)
    h = T // 2
    rows["first half"] = measures(standardise(L[:h]), quiet_mask(V[:h], CUTOFF), ref_u1=U1)
    rows["second half"] = measures(standardise(L[h:]), quiet_mask(V[h:], CUTOFF), ref_u1=U1)
    print(fmt(rows)[cols + ["F1_match_raw", "F1_match_dim"]].to_string())
    print("Note: one year is about 247 days, so Q = T/N is about 7.7. A negative smallest eigenvalue means the")
    print("one-year Dimson matrix is not a valid correlation matrix; lambda_1 and mean correlation are shown for direction only.")

    print("\nValidity by window length (share of rolling windows, step 21 days, whose Dimson matrix has no negative eigenvalue):")
    for Wn in (250, 375, 500, 617, 800):
        mins = [eig_desc(dimson_corr(standardise(L[a:a + Wn]), quiet_mask(V[a:a + Wn], CUTOFF)))[0][-1]
                for a in range(0, T - Wn + 1, 21)]
        print(f"  {Wn} days: {np.mean(np.array(mins) > 0):.0%} valid, median smallest eigenvalue {np.median(mins):.3f}")
    RW = 617
    roll = []
    for s in range(0, T - RW + 1, 21):
        sl = slice(s, s + RW)
        roll.append(measures(standardise(L[sl]), quiet_mask(V[sl], CUTOFF), ref_u1=U1))
    R = pd.DataFrame(roll)
    print(f"\nRolling {RW}-day windows (half the sample), step 21 days: {len(R)} windows")
    summ = R[["l1_growth", "corr_growth", "ER_raw", "ER_dim", "ED_raw", "ED_dim", "F1_match_raw", "F1_match_dim", "min_eig_dim"]]
    print(summ.describe(percentiles=[0.1, 0.5, 0.9]).loc[["min", "10%", "50%", "90%", "max"]].round(3).to_string())
    print(f"Share of windows where Dimson lambda_1 > raw: {np.mean(R.l1_growth > 0):.0%}; "
          f"mean correlation higher: {np.mean(R.corr_growth > 0):.0%}; "
          f"Dimson matrix valid (min eigenvalue > 0): {np.mean(R.min_eig_dim > 0):.0%}")
    R.to_csv(OUT.parent / f"robustness_rolling_windows_{DATA}.csv", index=False)

    # ---------------------------------------------------------- B: stock filter
    print("\n" + "=" * 78)
    print("B. STOCK FILTER: trading-frequency cut-off, rebuilt with main.ipynb cell 1")
    print("=" * 78)
    base_codes = set(log_r.columns)
    rows = {}
    for th in (0.70, 0.75, 0.80, 0.85, 0.90):
        d = build_panel(th)
        lr, vv = panel_arrays(d)
        added = [c for c in lr.columns if c not in base_codes]
        # corporate-action screen (main.ipynb note: >30% one-day moves must be checked);
        # for stocks outside the paper's 32, unchecked jumps are set to zero
        simple = np.expm1(lr[added]) if added else None
        n_jumps = int((simple.abs() > 0.30).values.sum()) if added else 0
        if added:
            lr.loc[:, added] = lr[added].where(simple.abs() <= 0.30, 0.0)
        Xt = standardise(lr.values)
        Qt = quiet_mask(vv.values, CUTOFF)
        r = measures(Xt, Qt)
        r["added"] = len(added)
        r["dropped"] = len(base_codes - set(lr.columns))
        r["jumps_zeroed"] = n_jumps
        r["zero_return_share"] = 100 * (lr.values == 0).mean()
        rows[f"TFR >= {th:.2f}"] = r
        if abs(th - 0.80) < 1e-9:
            same = (set(lr.columns) == base_codes) and lr.shape == L.shape and np.allclose(lr.values, L)
            print(f"Check: cut-off 0.80 rebuild equals the panel used here: {same}")
    print(fmt(rows)[cols + ["added", "dropped", "jumps_zeroed", "zero_return_share"]].to_string())

    sub = []
    for _ in range(500):
        idx = np.sort(rng.choice(N, 24, replace=False))
        sub.append(measures(X[:, idx], Q[:, idx]))
    S = pd.DataFrame(sub)
    print("\n500 random subsets of 24 of the 32 stocks:")
    print(S[["l1_growth", "corr_growth", "ER_raw", "ER_dim", "ED_raw", "ED_dim", "min_eig_dim"]]
          .describe(percentiles=[0.05, 0.5, 0.95]).loc[["min", "5%", "50%", "95%", "max"]].round(3).to_string())
    print(f"Share of subsets where Dimson lambda_1 > raw: {np.mean(S.l1_growth > 0):.0%}; "
          f"mean correlation higher: {np.mean(S.corr_growth > 0):.0%}")

    # ---------------------------------------------------------- C: lags
    print("\n" + "=" * 78)
    print("C. LAG LENGTH")
    print("=" * 78)
    rows = {}
    for k in (1, 2, 3, 5):
        rows[f"plain Dimson, {k} lag(s)"] = measures(X, Q, fixed=k)
    for c in (2, 3, 4, 5):
        rows[f"adaptive, cap {c} days" + (" (agreed)" if c == 3 else "")] = measures(X, Q, cap=c)
    print(fmt(rows)[cols].to_string())

    # ---------------------------------------------------------- D: portfolios
    print("\n" + "=" * 78)
    print("D. OUT-OF-SAMPLE MINIMUM-VARIANCE PORTFOLIOS (estimate 500 days, hold 21, rebalance)")
    print("=" * 78)
    EST, HOLD = 500, 21
    names = ["raw", "Dimson", "raw + LW", "Dimson + LW", "raw + RMT clip", "Dimson + RMT clip", "equal weight"]
    print("Dimson matrices are made valid by eigenvalue clipping (Rebonato & Jaeckel 1999) where needed.")
    daily = {n: [] for n in names}
    wts = {n: [] for n in names}
    for s in range(EST, T, HOLD):
        Le = L[s - EST: s]
        Ve = V[s - EST: s]
        Xe = standardise(Le)
        Qe = quiet_mask(Ve, CUTOFF)
        sd = Le.std(0, ddof=1)
        Cr = np.corrcoef(Xe.T)
        Cd = dimson_corr(Xe, Qe)
        delta = lw_shrink(Xe)
        mats = {"raw": Cr, "Dimson": clip_psd(Cd),
                "raw + LW": (1 - delta) * Cr + delta * np.eye(N),
                "Dimson + LW": (1 - delta) * Cd + delta * np.eye(N),
                "raw + RMT clip": rmt_clip(Cr, EST), "Dimson + RMT clip": rmt_clip(Cd, EST)}
        fut = L[s: s + HOLD]
        for n, C in mats.items():
            w = gmv(np.outer(sd, sd) * C)
            daily[n].append(fut @ w)
            wts[n].append(w)
        w = np.ones(N) / N
        daily["equal weight"].append(fut @ w)
        wts["equal weight"].append(w)
    daily = {n: np.concatenate(v) for n, v in daily.items()}
    n_oos = len(daily["raw"])
    nwk = n_oos // 5
    weekly = {n: v[: nwk * 5].reshape(nwk, 5).sum(1) for n, v in daily.items()}
    rows = {}
    for n in names:
        rows[n] = dict(
            weekly_vol_ann=100 * weekly[n].std(ddof=1) * np.sqrt(52),
            daily_vol_ann=100 * daily[n].std(ddof=1) * np.sqrt(250),
            max_abs_weight=np.mean([np.abs(w).max() for w in wts[n]]),
            short_share=np.mean([(w < 0).mean() for w in wts[n]]),
        )
    print(f"Out-of-sample days: {n_oos} ({nwk} weeks), {len(wts['raw'])} rebalances")
    print(pd.DataFrame(rows).T.round(3).to_string())
    for a, b in (("Dimson", "raw"), ("Dimson + LW", "raw + LW"), ("Dimson + RMT clip", "raw + RMT clip"),
                 ("Dimson + LW", "equal weight")):
        ci = block_boot_ratio(weekly[a], weekly[b], rng)
        ratio = weekly[a].var(ddof=1) / weekly[b].var(ddof=1)
        print(f"Weekly variance ratio {a} / {b}: {ratio:.3f} (95% CI {ci[0]:.3f} to {ci[1]:.3f})")


if __name__ == "__main__":
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main()
    OUT.with_name(f"robustness_checks_{DATA}_output.txt").write_text(buf.getvalue())
    print(buf.getvalue())
