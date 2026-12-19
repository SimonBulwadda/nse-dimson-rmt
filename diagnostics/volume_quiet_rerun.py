"""
Rerun of the adaptive streak rule with quiet days defined by trading volume
(revision log E1 option B + E2).

Quiet-day definitions compared:
  zero_return  : log return exactly 0 (old definition)
  no_volume    : no recorded volume (missing or 0)
  thin_5pct    : no volume, or volume below 5% of the stock's median daily volume
  thin_10pct   : same, 10%
  thin_25pct   : same, 25%

For each: share of returns given a 2- or 3-day look-back, matrix validity,
mean correlation and eigenvalues (clean normalisation), rule vs placebo with the
same number of extra look-backs on random days, and catch-up correlation
(return after a quiet spell vs the market's moves during the spell).

Run from repo root: python diagnostics/volume_quiet_rerun.py
"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import build_returns, eig_desc, load_panel, mp_edges, upper  # noqa: E402
from streak_lag_analysis import dimson_general  # noqa: E402
from stress_test_adaptive import MAXLAG, clean_norm, windows  # noqa: E402

OUT = Path(__file__).resolve().parent / "volume_quiet_rerun_output.txt"
N_PLACEBO = 500


def main():
    pd.set_option("display.width", 200)
    df = load_panel()
    price, log_r, std_r = build_returns(df)
    T, N = std_r.shape
    Q = T / N
    X = std_r.values
    stocks = list(std_r.columns)
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index)
    v = vol.fillna(0).values
    med = np.nanmedian(np.where(v > 0, v, np.nan), axis=0)

    quiet = {
        "zero_return": log_r.values == 0,
        "no_volume": v == 0,
        "thin_5pct": v < 0.05 * med,
        "thin_10pct": v < 0.10 * med,
        "thin_25pct": v < 0.25 * med,
    }
    C1 = clean_norm(dimson_general(X, {1: np.ones_like(X)}))
    ev1 = eig_desc(C1)[0]
    mkt = X.mean(axis=1)
    rng = np.random.default_rng(11)

    rows, catch = [], {}
    for name, Z in quiet.items():
        W = windows(Z)
        C = clean_norm(dimson_general(X, W))
        ev, V = eig_desc(C)
        _, lm2 = mp_edges(1 - ev[0] / N, Q)
        gain = upper(C).mean() - upper(C1).mean()
        pg, pl = np.zeros(N_PLACEBO), np.zeros(N_PLACEBO)
        for p in range(N_PLACEBO):
            Wp = {1: np.ones_like(X), 2: np.zeros_like(X), 3: np.zeros_like(X)}
            for j in range(N):
                idx = rng.permutation(np.arange(MAXLAG, T))
                Wp[2][idx[:int(W[2][:, j].sum())], j] = 1
                Wp[3][idx[:int(W[3][:, j].sum())], j] = 1
            Cp = clean_norm(dimson_general(X, Wp))
            pg[p] = upper(Cp).mean() - upper(C1).mean()
            pl[p] = eig_desc(Cp)[0][0]
        # catch-up correlation pooled over all stocks
        ys, ps = [], []
        per = {}
        for j in range(N):
            idx = [t for t in np.where(W[2][:, j] > 0)[0] if t >= 3]
            y = [X[t, j] for t in idx]
            pm = [mkt[t - 1] + mkt[t - 2] + (mkt[t - 3] if W[3][t, j] else 0) for t in idx]
            ys += y
            ps += pm
            per[stocks[j]] = (len(idx), np.corrcoef(y, pm)[0, 1] if len(idx) > 10 else np.nan)
        catch[name] = per
        rows.append(dict(
            quiet_def=name,
            quiet_days_pct=100 * Z.mean(),
            lookback2_pct=100 * W[2].mean(), lookback3_pct=100 * W[3].mean(),
            min_eig=ev.min(), mean_corr=upper(C).mean(), gain_vs_1lag=gain,
            placebo_gain_mean=pg.mean(), p_gain=np.mean(pg >= gain),
            l1=ev[0], placebo_l1_mean=pl.mean(), p_l1=np.mean(pl >= ev[0]),
            sig_corrected=int((ev > lm2).sum()),
            catchup_corr_pooled=np.corrcoef(ys, ps)[0, 1], catchup_n=len(ys)))
    print("Clean normalisation (each stock's variance kept at 1). 1-lag Dimson for reference: "
          f"mean corr {upper(C1).mean():.4f}, l1 {ev1[0]:.4f}.")
    print(f"p_gain / p_l1 = share of {N_PLACEBO} random placements that do at least as well as the rule "
          "(small = the rule picks the right days).")
    print(pd.DataFrame(rows).set_index("quiet_def").T.round(4).to_string())

    print("\nCatch-up correlation per stock (n returns after a quiet spell, correlation with missed market moves):")
    ct = pd.DataFrame({k: {s: f"{n:4d} {c:+.2f}" if n > 10 else f"{n:4d}   -  " for s, (n, c) in v_.items()}
                       for k, v_ in catch.items()})
    ct["zero_pct"] = (100 * (log_r == 0).mean()).round(1)
    print(ct.sort_values("zero_pct", ascending=False).to_string())


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    OUT.write_text(buf.getvalue())
    sys.stdout.write(buf.getvalue())
