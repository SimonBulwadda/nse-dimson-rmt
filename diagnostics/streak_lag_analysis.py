"""
Streak rule rework (revision log E1, on hold).

Part A: how each stock reacts to the market on the same day and 1, 2, 3 days later.
  - Dimson regression r_j(t) = a + sum_{l=0..3} b_l * m_j(t-l) + e, where m_j is the
    equal-weighted log return of the other 31 stocks. The share of the total
    response that arrives on each day is b_l / sum(b).
  - After a big market day (|m| > 1 sd), the share of stocks whose price has
    changed by day 0, 1, 2, 3.
Part B: a streak-conditioned Dimson matrix that actually changes the estimator.
  A return r_j(t) that follows k quiet days (zero-return streak ending at t-1)
  is paired with the other stocks' returns up to min(k+1, 3) days back.
  Lag 1 is always used, so it nests the standard one-lag Dimson; nothing older
  than 3 days is ever used. Compared with plain 1-lag and plain 3-lag Dimson.

Run from the repo root: python diagnostics/streak_lag_analysis.py
"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import (build_returns, eig_desc, load_panel, mp_edges,  # noqa: E402
                                 normalise, upper, zero_streak)

OUT = Path(__file__).resolve().parent / "streak_lag_analysis_output.txt"
MAXLAG = 3


def lagged(x, l):
    """x shifted down by l rows, zeros at the top (numpy)."""
    out = np.zeros_like(x)
    out[l:] = x[:-l]
    return out


def dimson_general(X, W):
    """X: T x N standardised returns. W[l]: T x N weights for lag l (1..3) on the
    LATER return: term sum_t X[t,j] * X[t-l,i] * W[l][t,j] / (T-1), symmetrised.
    Returns unnormalised matrix."""
    T = X.shape[0]
    D = X.T @ X / (T - 1)
    for l, w in W.items():
        A = (X * w).T @ lagged(X, l) / (T - 1)   # A[j,i] = later j, earlier i
        D = D + A + A.T
    return D


def summarise(name, C, Q, N, ref=None):
    ev, V = eig_desc(C)
    _, lmax1 = mp_edges(1.0, Q)
    _, lmax2 = mp_edges(1 - ev[0] / N, Q)
    row = dict(matrix=name, mean_corr=upper(C).mean(), min_eig=ev.min(),
               l1=ev[0], l2=ev[1], l3=ev[2], l4=ev[3], l5=ev[4], l6=ev[5],
               sig_sigma1=int((ev > lmax1).sum()), sig_1mL1N=int((ev > lmax2).sum()))
    return row, ev, V


def main():
    pd.set_option("display.width", 180)
    df = load_panel()
    price, log_r, std_r = build_returns(df)
    T, N = std_r.shape
    Q = T / N
    stocks = list(std_r.columns)
    R = log_r.values

    # ------------------------------------------------------------------ A1
    print("=" * 78)
    print("A1. HOW MUCH OF EACH STOCK'S RESPONSE TO THE MARKET ARRIVES ON DAY 0..3")
    print("=" * 78)
    rows = []
    B = np.zeros((N, MAXLAG + 1))
    for j, s in enumerate(stocks):
        m = (R.sum(axis=1) - R[:, j]) / (N - 1)
        Xr = np.column_stack([np.ones(T)] + [lagged(m[:, None], l)[:, 0] if l else m for l in range(MAXLAG + 1)])
        y = R[:, j]
        Xr, y = Xr[MAXLAG:], y[MAXLAG:]
        b, *_ = np.linalg.lstsq(Xr, y, rcond=None)
        e = y - Xr @ b
        s2 = e @ e / (len(y) - Xr.shape[1])
        se = np.sqrt(np.diag(s2 * np.linalg.inv(Xr.T @ Xr)))
        bl, tl = b[1:], b[1:] / se[1:]
        B[j] = bl
        tot = bl.sum()
        rows.append(dict(stock=s, zero_pct=100 * (log_r[s] == 0).mean(),
                         b0=bl[0], b1=bl[1], b2=bl[2], b3=bl[3], total=tot,
                         t1=tl[1], t2=tl[2], t3=tl[3],
                         share_day0=100 * bl[0] / tot, share_day1=100 * bl[1] / tot,
                         share_day2=100 * bl[2] / tot, share_day3=100 * bl[3] / tot))
    tab = pd.DataFrame(rows).set_index("stock").sort_values("zero_pct", ascending=False)
    print("b_l = response to the market l days earlier; t = t-statistic; share = % of total response")
    print(tab.round(2).to_string())
    tot = B.sum()
    print(f"\nAll stocks pooled: share of total response on day 0 {100*B[:,0].sum()/tot:.1f}%, "
          f"day 1 {100*B[:,1].sum()/tot:.1f}%, day 2 {100*B[:,2].sum()/tot:.1f}%, day 3 {100*B[:,3].sum()/tot:.1f}%")
    for l in (1, 2, 3):
        col = tab[f"t{l}"]
        print(f"Stocks with a significant (|t| > 1.96) response at day {l}: {(col.abs() > 1.96).sum()} of {N} "
              f"(positive: {(col > 1.96).sum()})")

    # ------------------------------------------------------------------ A2
    print("\n" + "=" * 78)
    print("A2. AFTER A BIG MARKET DAY, HOW SOON DOES EACH STOCK'S PRICE MOVE?")
    print("=" * 78)
    mkt = R.mean(axis=1)
    big = np.where(np.abs(mkt) > mkt.std())[0]
    big = big[big < T - MAXLAG]
    moved = (R != 0)
    cum = np.zeros((N, MAXLAG + 1))
    for d in range(MAXLAG + 1):
        any_move = np.zeros((len(big), N), dtype=bool)
        for k in range(d + 1):
            any_move |= moved[big + k]
        cum[:, d] = any_move.mean(axis=0)
    ctab = pd.DataFrame(100 * cum, index=stocks, columns=[f"by_day{d}" for d in range(MAXLAG + 1)])
    ctab["zero_pct"] = 100 * (log_r == 0).mean().values
    ctab = ctab.sort_values("zero_pct", ascending=False)
    print(f"{len(big)} big market days (|market return| > 1 sd). % of those days on which the stock's price had moved:")
    print(ctab.round(1).to_string())
    print(f"\nAll stocks: moved same day {100*cum[:,0].mean():.1f}%, by day 1 {100*cum[:,1].mean():.1f}%, "
          f"by day 2 {100*cum[:,2].mean():.1f}%, by day 3 {100*cum[:,3].mean():.1f}%")
    still = (1 - cum[:, 3])
    print(f"Stock-days still unmoved after 3 days: {100*still.mean():.1f}% "
          f"(highest: " + ", ".join(f"{stocks[i]} {100*still[i]:.0f}%" for i in np.argsort(-still)[:4]) + ")")

    # ------------------------------------------------------------------ B
    print("\n" + "=" * 78)
    print("B. STREAK-CONDITIONED DIMSON THAT CHANGES THE ESTIMATOR")
    print("=" * 78)
    X = std_r.values
    s_prev = zero_streak(log_r).shift(1).fillna(0).values  # quiet days just before t
    ones = np.ones_like(X)
    W_1 = {1: ones}
    W_3 = {1: ones, 2: ones, 3: ones}
    win = np.minimum(s_prev + 1, MAXLAG)               # lags allowed for r_j(t)
    W_sc = {l: (win >= l).astype(float) for l in (1, 2, 3)}
    print(f"Share of returns allowed lag 2: {100*W_sc[2].mean():.1f}%, lag 3: {100*W_sc[3].mean():.1f}%")
    # volume-based variant: quiet = no recorded volume
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index)
    notrade = (vol.isna() | (vol == 0))
    nt_frame = pd.DataFrame(np.where(notrade.values, 0.0, 1.0), index=std_r.index, columns=stocks)
    s_prev_v = zero_streak(nt_frame).shift(1).fillna(0).values
    win_v = np.minimum(s_prev_v + 1, MAXLAG)
    W_scv = {l: (win_v >= l).astype(float) for l in (1, 2, 3)}

    C_raw = std_r.corr().values
    mats = {
        "raw": C_raw,
        "dimson_1lag (paper)": normalise(dimson_general(X, W_1)),
        "dimson_3lag": normalise(dimson_general(X, W_3)),
        "streak_adaptive (zero returns)": normalise(dimson_general(X, W_sc)),
        "streak_adaptive (no volume)": normalise(dimson_general(X, W_scv)),
    }
    res, evs, vecs = [], {}, {}
    for k, C in mats.items():
        r, ev, V = summarise(k, C, Q, N)
        res.append(r)
        evs[k], vecs[k] = ev, V
    print(pd.DataFrame(res).set_index("matrix").round(4).to_string())
    base = mats["dimson_1lag (paper)"]
    for k in ("dimson_3lag", "streak_adaptive (zero returns)", "streak_adaptive (no volume)"):
        d = upper(mats[k]) - upper(base)
        print(f"{k} vs 1-lag: mean |change| per pair {np.abs(d).mean():.4f}, max {np.abs(d).max():.4f}, "
              f"pairs up {np.mean(d > 0)*100:.0f}%")

    # which stocks gain most from the adaptive window
    sc = mats["streak_adaptive (zero returns)"]
    gain = pd.Series([np.mean(np.delete(sc[i] - base[i], i)) for i in range(N)], index=stocks)
    zp = (log_r == 0).mean() * 100
    g = pd.DataFrame({"zero_pct": zp, "mean_corr_change_vs_1lag": gain}).sort_values("mean_corr_change_vs_1lag", ascending=False)
    print("\nPer stock: average change in its correlations, adaptive vs 1-lag")
    print(g.round(4).to_string())
    print(f"Correlation between a stock's zero-return rate and its gain: {np.corrcoef(g.zero_pct, g.mean_corr_change_vs_1lag)[0,1]:.3f}")


    # ------------------------------------------------------------------ C
    print("\n" + "=" * 78)
    print("C. WHY THE LEAST-TRADED STOCKS DO NOT GAIN MOST")
    print("=" * 78)
    D1 = dimson_general(X, W_1)
    Dsc = dimson_general(X, W_sc)
    C1, Csc = normalise(D1), normalise(Dsc)
    d1 = np.diag(D1)
    Cnum = Dsc / np.sqrt(np.outer(d1, d1))   # new cross terms, old diagonal
    mkt = X.mean(axis=1)
    rows = []
    for i, s in enumerate(stocks):
        tot = np.mean(np.delete(Csc[i] - C1[i], i))
        cross = np.mean(np.delete(Cnum[i] - C1[i], i))
        as_q = as_l = 0.0
        for l in (2, 3):
            A = (X * W_sc[l]).T @ lagged(X, l) / (T - 1)
            as_q += np.mean(np.delete(A[i], i))
            as_l += np.mean(np.delete(A[:, i], i))
        idx = [t for t in np.where(W_sc[2][:, i] > 0)[0] if t >= 3]
        past = [mkt[t - 1] + mkt[t - 2] + (mkt[t - 3] if W_sc[3][t, i] else 0) for t in idx]
        rows.append(dict(stock=s, zero_pct=100 * (log_r[s] == 0).mean(), gain=tot,
                         from_new_links=cross, from_own_variance=tot - cross,
                         as_catching_up=as_q, as_leader=as_l, catchup_days=len(idx),
                         catchup_corr_with_missed_market=np.corrcoef([X[t, i] for t in idx], past)[0, 1]))
    ct = pd.DataFrame(rows).set_index("stock").sort_values("zero_pct", ascending=False)
    print(ct.round(4).to_string())
    print("catchup_corr_with_missed_market: correlation between the return after a quiet spell")
    print("and the market's moves during that spell. Near 0 = nothing to catch up on.")

    # permutation check for the adaptive matrix (circular shifts, 500 reps)
    print("\nCircular-shift permutation test for the adaptive matrix (500 reps, same as paper but fewer reps):")
    rng = np.random.default_rng(42)
    zero_mask = (log_r == 0).values
    obs = evs["streak_adaptive (zero returns)"][:8]
    null = np.zeros((500, 8))
    for p in range(500):
        sh = rng.integers(1, T, size=N)
        Xp = np.column_stack([np.roll(X[:, j], sh[j]) for j in range(N)])
        Zp = np.column_stack([np.roll(zero_mask[:, j], sh[j]) for j in range(N)])
        sp = zero_streak(pd.DataFrame(np.where(Zp, 0.0, 1.0))).shift(1).fillna(0).values
        wp = np.minimum(sp + 1, MAXLAG)
        Wp = {l: (wp >= l).astype(float) for l in (1, 2, 3)}
        null[p] = eig_desc(normalise(dimson_general(Xp, Wp)))[0][:8]
    for r in range(8):
        print(f"  rank {r+1}: observed {obs[r]:.4f}, null 95% {np.percentile(null[:, r], 95):.4f}, "
              f"p = {np.mean(null[:, r] >= obs[r]):.3f}")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    OUT.write_text(buf.getvalue())
    sys.stdout.write(buf.getvalue())
