"""
Hostile-referee stress test of the adaptive (streak-conditioned) Dimson matrix.

1. Validity: smallest eigenvalue under two normalisations.
2. Normalisation: paper's (divide by adjusted variance) vs clean (keep variance = 1).
3. Is the gain just "more lags"? Compare with fixed 2- and 3-lag Dimson, and a
   placebo that gives the same number of extended look-backs to random returns.
4. Simulation with a known factor structure and injected non-trading: which
   estimator gets closest to the truth?
5. Stability across subperiods.

Run from repo root: python diagnostics/stress_test_adaptive.py
"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import build_returns, eig_desc, load_panel, mp_edges, normalise, upper  # noqa: E402
from streak_lag_analysis import dimson_general, lagged  # noqa: E402

OUT = Path(__file__).resolve().parent / "stress_test_adaptive_output.txt"
MAXLAG = 3


def streak_np(is_zero):
    out = np.zeros(is_zero.shape, dtype=int)
    run = np.zeros(is_zero.shape[1], dtype=int)
    for t in range(is_zero.shape[0]):
        run = np.where(is_zero[t], run + 1, 0)
        out[t] = run
    return out


def windows(is_zero):
    s = streak_np(is_zero)
    s_prev = np.vstack([np.zeros((1, s.shape[1]), int), s[:-1]])
    win = np.minimum(s_prev + 1, MAXLAG)
    return {l: (win >= l).astype(float) for l in (1, 2, 3)}


def clean_norm(D):
    """Keep the new cross terms, set variances back to the plain ones (diag = 1
    on standardised data)."""
    C = D.copy()
    np.fill_diagonal(C, 1.0)
    return C


def build_all(X, is_zero, norm=normalise):
    ones = np.ones_like(X)
    W = {
        "raw": {},
        "dimson_1lag": {1: ones},
        "dimson_2lag": {1: ones, 2: ones},
        "dimson_3lag": {1: ones, 2: ones, 3: ones},
        "adaptive": windows(is_zero),
    }
    return {k: (np.corrcoef(X.T) if k == "raw" else norm(dimson_general(X, w))) for k, w in W.items()}


def standardise(R):
    return (R - R.mean(0)) / R.std(0, ddof=1)


def main():
    pd.set_option("display.width", 180)
    df = load_panel()
    price, log_r, std_r = build_returns(df)
    T, N = std_r.shape
    Q = T / N
    X = std_r.values
    Z = (log_r.values == 0)
    _, lmax_paper = mp_edges(1.0, Q)

    def stats(C):
        ev = eig_desc(C)[0]
        _, lm2 = mp_edges(1 - ev[0] / N, Q)
        return dict(mean_corr=upper(C).mean(), min_eig=ev.min(), l1=ev[0], l2=ev[1], l3=ev[2],
                    l4=ev[3], l5=ev[4], sig_paper=int((ev > lmax_paper).sum()), sig_corrected=int((ev > lm2).sum()))

    # ---------------------------------------------------------------- 1, 2
    print("=" * 78)
    print("1-2. VALIDITY AND NORMALISATION")
    print("=" * 78)
    for label, nf in (("paper normalisation (divide by adjusted variance)", normalise),
                      ("clean normalisation (variance kept at 1)", clean_norm)):
        print(f"\n{label}")
        M = build_all(X, Z, nf)
        print(pd.DataFrame({k: stats(v) for k, v in M.items()}).T.round(4).to_string())

    # ---------------------------------------------------------------- 3
    print("\n" + "=" * 78)
    print("3. IS THE GAIN JUST MORE LAGS? PLACEBO WITH RANDOMLY PLACED LOOK-BACKS")
    print("=" * 78)
    Wa = windows(Z)
    Ca = clean_norm(dimson_general(X, Wa))
    C1 = clean_norm(dimson_general(X, {1: np.ones_like(X)}))
    real_gain = upper(Ca).mean() - upper(C1).mean()
    real_l1 = eig_desc(Ca)[0][0]
    rng = np.random.default_rng(1)
    pg, pl = [], []
    for _ in range(300):
        Wp = {1: np.ones_like(X)}
        for l in (2, 3):
            Wp[l] = np.zeros_like(X)
        for j in range(N):  # same number of 2- and 3-day look-backs per stock, random days
            n2, n3 = int(Wa[2][:, j].sum()), int(Wa[3][:, j].sum())
            idx = rng.permutation(np.arange(MAXLAG, T))
            Wp[2][idx[:n2], j] = 1
            Wp[3][idx[:n3], j] = 1
        Cp = clean_norm(dimson_general(X, Wp))
        pg.append(upper(Cp).mean() - upper(C1).mean())
        pl.append(eig_desc(Cp)[0][0])
    pg, pl = np.array(pg), np.array(pl)
    print(f"Mean-correlation gain over 1-lag: rule {real_gain:.4f}; placebo mean {pg.mean():.4f}, 95th pct {np.percentile(pg, 95):.4f}; "
          f"p = {np.mean(pg >= real_gain):.3f}")
    print(f"Largest eigenvalue: rule {real_l1:.4f}; placebo mean {pl.mean():.4f}, 95th pct {np.percentile(pl, 95):.4f}; "
          f"p = {np.mean(pl >= real_l1):.3f}")
    print("-> p small = the rule's gain comes from WHICH returns get the extra look-back, not just from adding lags.")

    # ---------------------------------------------------------------- 4
    print("\n" + "=" * 78)
    print("4. SIMULATION: KNOWN FACTORS + INJECTED NON-TRADING")
    print("=" * 78)
    zr = Z.mean(0)
    vol = log_r.values.std(0)
    rng = np.random.default_rng(2026)
    K = 3
    n_sims = 100
    rec = {k: [] for k in ("raw", "dimson_1lag", "dimson_2lag", "dimson_3lag", "adaptive", "placebo")}
    for sim in range(n_sims):
        # true model: market + 2 sector factors, idiosyncratic noise
        beta = np.column_stack([rng.uniform(0.3, 0.8, N),
                                np.where(np.arange(N) < N // 2, rng.uniform(0.35, 0.6, N), 0),
                                np.where(np.arange(N) >= N // 2, rng.uniform(0.15, 0.35, N), 0)])
        F = rng.standard_normal((T + 1, K))
        E = rng.standard_normal((T + 1, N))
        true_r = F @ beta.T + E
        L = beta @ beta.T + np.eye(N)
        C_true = L / np.sqrt(np.outer(np.diag(L), np.diag(L)))
        ev_t, V_t = eig_desc(C_true)
        # non-trading: stock j trades each day with prob 1 - p_j, p_j matched to real zero rate
        p = np.clip(zr * 0.8, 0.02, 0.4)
        trades = rng.random((T + 1, N)) > p[None, :]
        trades[0] = True
        logp = np.cumsum(true_r, axis=0)
        last = np.zeros_like(logp)
        for t in range(T + 1):
            last[t] = np.where(trades[t], logp[t], last[t - 1] if t else logp[t])
        obs = np.diff(last, axis=0)
        Xs = standardise(obs)
        Ms = build_all(Xs, obs == 0, clean_norm)
        Wa_s = windows(obs == 0)
        Wp = {1: np.ones_like(Xs), 2: np.zeros_like(Xs), 3: np.zeros_like(Xs)}
        for j in range(N):
            idx = rng.permutation(np.arange(MAXLAG, T))
            Wp[2][idx[:int(Wa_s[2][:, j].sum())], j] = 1
            Wp[3][idx[:int(Wa_s[3][:, j].sum())], j] = 1
        Ms["placebo"] = clean_norm(dimson_general(Xs, Wp))
        for k, C in Ms.items():
            ev, V = eig_desc(C)
            err = np.sqrt(np.mean((upper(C) - upper(C_true)) ** 2))
            ov = np.abs(np.sum(V[:, :K] * V_t[:, :K], axis=0))
            sub = np.sqrt(np.sum((V_t[:, :K].T @ V[:, :K]) ** 2) / K)
            rec[k].append(dict(rmse=err, l1_err=ev[0] - ev_t[0], ov1=ov[0], ov2=ov[1], ov3=ov[2], top3_space=sub,
                               mean_bias=upper(C).mean() - upper(C_true).mean()))
    sim_tab = pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in rec.items()}).T
    print(f"{n_sims} simulations, N={N}, T={T}, 3 true factors, non-trading probability per stock 2-36%.")
    print("rmse = typical error in a pair's correlation vs the truth; mean_bias = average over/under-statement;")
    print("ov1..3 = overlap of the estimated top-3 factors with the true ones (1 = perfect);")
    print("top3_space = how well the estimated top-3 factors span the true ones together (1 = perfect).")
    print("placebo = same number of extra look-backs as the rule, placed on random days.")
    print(sim_tab.round(4).to_string())

    # ---------------------------------------------------------------- 5
    print("\n" + "=" * 78)
    print("5. STABILITY ACROSS SUBPERIODS")
    print("=" * 78)
    dates = std_r.index
    full = {k: eig_desc(v) for k, v in build_all(X, Z, clean_norm).items()}
    periods = {"2021-2022": (dates.year <= 2022), "2023-2025": (dates.year >= 2023)}
    for y in sorted(set(dates.year)):
        periods[str(y)] = dates.year == y
    rows = []
    for name, m in periods.items():
        Rp = log_r.values[m]
        Xp = standardise(Rp)
        Mp = build_all(Xp, Rp == 0, clean_norm)
        Tp = m.sum()
        _, lm = mp_edges(1.0, Tp / N)
        for k in ("raw", "dimson_1lag", "dimson_3lag", "adaptive"):
            ev, V = eig_desc(Mp[k])
            _, lm2 = mp_edges(1 - ev[0] / N, Tp / N)
            ov = np.abs(np.sum(V[:, :3] * full[k][1][:, :3], axis=0))
            rows.append(dict(period=name, matrix=k, T=int(Tp), mean_corr=upper(Mp[k]).mean(), l1=ev[0],
                             sig_corrected=int((ev > lm2).sum()), ov_f1=ov[0], ov_f2=ov[1], ov_f3=ov[2]))
    print("ov_f1..3 = overlap of the period's top factors with the full-sample ones.")
    print(pd.DataFrame(rows).set_index(["period", "matrix"]).round(3).to_string())


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    OUT.write_text(buf.getvalue())
    sys.stdout.write(buf.getvalue())
