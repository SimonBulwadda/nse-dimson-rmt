"""
Referee diagnostics for IREF-D-26-13352 (step 1 of the revision).

This script does NOT change the method. It rebuilds the matrices exactly as
returns.ipynb (cell 0) does, checks that it reproduces the saved CSVs, and then
runs the checks the referees asked about:

  1. Streak-conditioned indicator: is it a no-op? On which series is it applied?
     How many zero-return streaks longer than 3 days exist per stock?
  2. Positive semidefiniteness and normalisation of the Dimson-adjusted matrix,
     and how much of the mean-correlation increase comes from renormalisation.
  3. Marchenko-Pastur bounds with sigma^2 = 1 - lambda_1/N (and the iterative
     Laloux et al. variant), signal counts for raw vs adjusted.
  4. Eigenvector overlaps |u_raw . u_adj| for the top 5, the lambda_3 / lambda_4
     gap, and a block-bootstrap check of how stable eigenvectors 3 and 4 are.
  5. Volume data: split zero-return days into no-trade days vs traded-but-
     unchanged-price days.

Run from the repository root:
    python diagnostics/referee_diagnostics.py
Output is printed and also written to diagnostics/referee_diagnostics_output.txt
"""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "referee_diagnostics_output.txt"
MAX_STREAK = 3
TOP_K = 5
N_BOOT = 500
BLOCK = 20
SEED = 7


# -----------------------------------------------------------------------------
# Pipeline, copied from returns.ipynb cell 0 (unchanged logic)
# -----------------------------------------------------------------------------
def load_panel():
    df = pd.read_csv(ROOT / "NSE_master_cleaned.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def build_returns(df):
    price = df.pivot(index="Date", columns="Code", values="Day Price")
    log_r = np.log(price / price.shift(1)).dropna(how="all").fillna(0)
    std_r = (log_r - log_r.mean()) / log_r.std()
    return price, log_r, std_r


def zero_streak(returns_df):
    """Length of the run of exact zeros ending at t (inclusive)."""
    is_zero = (returns_df == 0).values
    out = np.zeros_like(is_zero, dtype=int)
    for j in range(is_zero.shape[1]):
        run = 0
        for i in range(is_zero.shape[0]):
            run = run + 1 if is_zero[i, j] else 0
            out[i, j] = run
    return pd.DataFrame(out, index=returns_df.index, columns=returns_df.columns)


def cross_cov(a, b):
    n = len(a)
    return pd.DataFrame(a.values.T @ b.values / (n - 1), index=a.columns, columns=b.columns)


def dimson_pieces(series, streak_source=None, max_streak=MAX_STREAK):
    """Return (unnormalised Dimson matrix, mask) as in returns.ipynb.
    streak_source: frame on which streaks are detected (the notebook uses the
    same standardised frame it lags)."""
    src = series if streak_source is None else streak_source
    lag_streak = zero_streak(src).shift(1).fillna(0)
    mask = lag_streak <= max_streak
    lag1 = series.shift(1).fillna(0)
    lag1_masked = lag1.where(mask, other=0.0)
    cov0 = series.cov()
    cov1 = cross_cov(series, lag1_masked)
    return cov0 + cov1 + cov1.T, mask, cov0, cov1


def normalise(m):
    d = np.sqrt(np.diag(m))
    return m / np.outer(d, d)


def upper(m):
    m = np.asarray(m)
    return m[np.triu_indices_from(m, k=1)]


def eig_desc(m):
    w, v = np.linalg.eigh(np.asarray(m))
    return w[::-1], v[:, ::-1]


def mp_edges(sigma2, q):
    return sigma2 * (1 - 1 / np.sqrt(q)) ** 2, sigma2 * (1 + 1 / np.sqrt(q)) ** 2


def iterative_sigma2(evals, n, q, max_iter=10):
    """Laloux et al. (1999)-style iteration: remove the eigenvalues currently
    above lambda_max from the trace, recompute sigma^2 and lambda_max, repeat.
    Returns the path of (k, sigma^2, lambda_max). If k never settles, the
    signal/noise boundary is not well defined for this spectrum."""
    k, path = 1, []
    for _ in range(max_iter):
        s2 = 1 - evals[:k].sum() / n
        _, lmax = mp_edges(s2, q)
        k_new = int((evals > lmax).sum())
        path.append((k, round(s2, 4), round(lmax, 4), k_new))
        if k_new == k or s2 <= 0:
            break
        k = k_new
    return path


def runs_longer_than(col_is_zero, k):
    """Number of zero runs longer than k, and days inside them."""
    runs, n, days = [], 0, 0
    for z in col_is_zero:
        if z:
            n += 1
        else:
            if n:
                runs.append(n)
            n = 0
    if n:
        runs.append(n)
    long = [r for r in runs if r > k]
    return len(long), sum(long), (max(runs) if runs else 0)


def main():
    pd.set_option("display.width", 160)
    pd.set_option("display.max_rows", 100)
    df = load_panel()
    price, log_r, std_r = build_returns(df)
    T, N = std_r.shape
    Q = T / N
    stocks = list(std_r.columns)

    print("=" * 78)
    print("0. REPRODUCTION CHECK")
    print("=" * 78)
    print(f"T = {T}, N = {N}, Q = {Q:.4f}")
    C_raw = std_r.corr()
    D_unnorm, mask, cov0, cov1 = dimson_pieces(std_r)
    C_dim = normalise(D_unnorm)
    saved_raw = pd.read_csv(ROOT / "C_raw_matrix.csv", index_col=0)
    saved_dim = pd.read_csv(ROOT / "C_dimson_matrix.csv", index_col=0)
    print(f"max |C_raw - saved C_raw_matrix.csv|       = {np.abs(C_raw.values - saved_raw.values).max():.2e}")
    print(f"max |C_dimson - saved C_dimson_matrix.csv| = {np.abs(C_dim.values - saved_dim.values).max():.2e}")

    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("1. STREAK-CONDITIONED INDICATOR")
    print("=" * 78)
    n_exact_zero_std = int((std_r == 0).values.sum())
    n_exact_zero_log = int((log_r == 0).values.sum())
    print("In returns.ipynb the streak is computed on STANDARDISED returns,")
    print("and the mask is applied to the lagged STANDARDISED returns.")
    print(f"Exact zeros in standardised returns: {n_exact_zero_std} of {std_r.size}")
    print(f"Exact zeros in raw log returns:      {n_exact_zero_log} of {log_r.size} "
          f"({100 * n_exact_zero_log / log_r.size:.2f}%)")
    print(f"Lag observations masked by the notebook's rule: {int((~mask).values.sum())}")
    D_nomask = std_r.cov() + cross_cov(std_r, std_r.shift(1).fillna(0)) + cross_cov(std_r, std_r.shift(1).fillna(0)).T
    print(f"max |C_dimson(with mask) - C_dimson(no mask)| = "
          f"{np.abs(C_dim.values - normalise(D_nomask).values).max():.2e}")
    print("  -> As implemented, the mask never fires: a zero log return becomes")
    print("     -mean/std after standardising, so (std_r == 0) is never true.")

    # Referee 1's version: streaks detected on raw log returns
    _, mask_l, _, _ = dimson_pieces(log_r, streak_source=log_r)
    lag_l = log_r.shift(1).fillna(0)
    masked_vals = lag_l.values[~mask_l.values]
    print(f"\nIf streaks are detected on raw log returns (the paper's description):")
    print(f"  lag observations masked: {int((~mask_l).values.sum())} "
          f"({100 * (~mask_l).values.mean():.2f}% of all)")
    print(f"  max |r_j(t-1)| over masked cells = {np.abs(masked_vals).max() if masked_vals.size else 0:.2e}")
    print("  -> every masked lag value is already exactly 0, so zeroing it changes")
    print("     nothing: the indicator is a no-op by construction (Referee 1 is right).")
    # Mixed: streak on raw, mask applied to standardised lag (the only way it can bite)
    D_mixed, mask_m, _, _ = dimson_pieces(std_r, streak_source=log_r)
    C_mixed = normalise(D_mixed)
    print("If instead streaks are detected on raw returns but the mask is applied")
    print("to the standardised lag (non-zero constant -mean/std), the change is:")
    print(f"  max |dC| = {np.abs(C_mixed.values - C_dim.values).max():.4f}, "
          f"mean off-diag corr {upper(C_dim).mean():.4f} -> {upper(C_mixed).mean():.4f}")
    print("  -> a demeaning artefact, not a liquidity correction.")

    rows = []
    for s in stocks:
        z = (log_r[s] == 0).values
        n_long, days_long, longest = runs_longer_than(z, MAX_STREAK)
        rows.append(dict(stock=s, zero_pct=100 * z.mean(), streaks_gt3=n_long,
                         days_in_streaks_gt3=days_long, longest_streak=longest,
                         masked_lags=int((~mask_l[s]).sum())))
    streak_tab = pd.DataFrame(rows).set_index("stock").sort_values("zero_pct", ascending=False)
    print("\nZero-return streaks (raw log returns), per stock:")
    print(streak_tab.round(2).to_string())
    print(f"\nTotal streaks > {MAX_STREAK} days: {streak_tab.streaks_gt3.sum()}  "
          f"(stocks with at least one: {(streak_tab.streaks_gt3 > 0).sum()} of {N})")

    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("2. PSD AND NORMALISATION OF THE DIMSON MATRIX")
    print("=" * 78)
    ev_raw, V_raw = eig_desc(C_raw)
    ev_dim, V_dim = eig_desc(C_dim)
    ev_unn = eig_desc(D_unnorm)[0]
    print(f"min eigenvalue  C_raw          = {ev_raw.min():.6f}")
    print(f"min eigenvalue  C_dimson       = {ev_dim.min():.6f}")
    print(f"min eigenvalue  unnormalised D = {ev_unn.min():.6f}")
    print(f"trace C_raw = {np.trace(C_raw.values):.4f}, trace C_dimson = {np.trace(C_dim.values):.4f}")
    print(f"sum of eigenvalues: raw {ev_raw.sum():.4f}, dimson {ev_dim.sum():.4f} "
          "(fixed at N, so the spectrum cannot be lifted uniformly)")
    print("\nFull spectra (descending):")
    spec = pd.DataFrame({"rank": np.arange(1, N + 1), "raw": ev_raw, "dimson": ev_dim,
                         "diff": ev_dim - ev_raw}).set_index("rank")
    print(spec.round(4).to_string())

    diag = np.diag(D_unnorm.values)  # = 1 + 2*rho1_i (standardised returns)
    rho1 = np.diag(cov1.values)
    dtab = pd.DataFrame({"adj_variance": diag, "lag1_autocorr": rho1,
                         "zero_pct": 100 * (log_r == 0).mean().values}, index=stocks)
    dtab = dtab.sort_values("adj_variance")
    print("\nNormalisation: C_dimson = D / sqrt(diag(D) diag(D)^T), where")
    print("diag(D)_i = Var(r_i) + 2*Cov(r_i(t), r_i(t-1)) = 1 + 2*rho1_i on standardised returns.")
    print(f"Adjusted diagonals < 1 (negative autocorrelation): {(diag < 1).sum()} of {N}")
    print(f"Adjusted diagonals <= 0: {(diag <= 0).sum()}")
    print(f"Range of adjusted diagonals: {diag.min():.4f} to {diag.max():.4f}, median {np.median(diag):.4f}")
    print(dtab.round(4).to_string())

    off_raw = upper(C_raw)
    off_dim = upper(C_dim)
    off_num = upper(D_unnorm)  # numerator only: denominator kept at raw variances (=1)
    print("\nMean off-diagonal correlation:")
    print(f"  raw                                   {off_raw.mean():.4f}")
    print(f"  Dimson numerator / raw variances      {off_num.mean():.4f}")
    print(f"  Dimson numerator / adjusted variances {off_dim.mean():.4f}  (what the paper reports)")
    tot = off_dim.mean() - off_raw.mean()
    from_num = off_num.mean() - off_raw.mean()
    from_norm = off_dim.mean() - off_num.mean()
    print(f"  total increase {tot:+.4f} ({100 * tot / off_raw.mean():+.1f}% relative)")
    print(f"    from lead-lag cross-covariances: {from_num:+.4f} ({100 * from_num / tot:.1f}% of increase)")
    print(f"    from dividing by adjusted (shrunk) variances: {from_norm:+.4f} ({100 * from_norm / tot:.1f}% of increase)")
    print(f"  pairs with |C_dimson| > 1: {(np.abs(off_dim) > 1).sum()}")
    ev_num = eig_desc(D_unnorm)[0]
    print(f"  lambda_1: raw {ev_raw[0]:.4f}, numerator-only {ev_num[0]:.4f}, normalised Dimson {ev_dim[0]:.4f}")

    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("3. MARCHENKO-PASTUR BOUNDS AND SIGNAL COUNTS")
    print("=" * 78)
    res, paths = [], {}
    for name, ev in (("raw", ev_raw), ("dimson", ev_dim)):
        lmin1, lmax1 = mp_edges(1.0, Q)
        s2 = 1 - ev[0] / N
        lmin2, lmax2 = mp_edges(s2, Q)
        path = iterative_sigma2(ev, N, Q)
        res.append(dict(matrix=name, lambda1=ev[0],
                        lmax_sigma1=lmax1, n_sig_sigma1=int((ev > lmax1).sum()),
                        sigma2_1mL1N=s2, lmax_1mL1N=lmax2, n_sig_1mL1N=int((ev > lmax2).sum())))
        paths[name] = path
    print(pd.DataFrame(res).set_index("matrix").T.round(4).to_string())
    print("\nIterative sigma^2 (remove all current signal eigenvalues, recompute):")
    for name, path in paths.items():
        print(f"  {name}: " + " -> ".join(f"k={k}: s2={s2}, lmax={lm}, count={kn}" for k, s2, lm, kn in path))
    print("  -> if the count keeps growing, there is no stable bulk edge: the")
    print("     spectrum is a continuum and the signal count depends on the sigma^2 choice.")
    print("\nEigenvalues 1-6 relative to each bound:")
    print(spec.head(6).round(4).to_string())

    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("4. EIGENVECTOR OVERLAPS AND THE lambda_3 / lambda_4 GAP")
    print("=" * 78)
    ov = np.abs(V_raw[:, :TOP_K].T @ V_dim[:, :TOP_K])
    ovdf = pd.DataFrame(ov, index=[f"raw u{i+1}" for i in range(TOP_K)],
                        columns=[f"adj u{i+1}" for i in range(TOP_K)])
    print("|u_raw_i . u_adj_j| (rows raw, cols adjusted):")
    print(ovdf.round(3).to_string())
    print("Diagonal overlaps: " + ", ".join(f"{ov[i, i]:.3f}" for i in range(TOP_K)))
    print(f"Random-vector benchmark for N={N}: E|u.v| ~ sqrt(2/(pi N)) = {np.sqrt(2 / (np.pi * N)):.3f}")
    bulk_spacing = np.mean(-np.diff(ev_dim[5:]))
    for name, ev in (("raw", ev_raw), ("dimson", ev_dim)):
        g = ev[2] - ev[3]
        print(f"{name}: lambda3 = {ev[2]:.4f}, lambda4 = {ev[3]:.4f}, gap = {g:.4f} "
              f"({100 * g / ev[3]:.2f}% of lambda4)")
    print(f"mean spacing of dimson bulk eigenvalues (rank 6..N) = {bulk_spacing:.4f}")

    # Block bootstrap: stability of u3, u4 and of the lambda3-lambda4 ordering
    rng = np.random.default_rng(SEED)
    X = std_r.values
    nblk = int(np.ceil(T / BLOCK))
    ov_boot = np.zeros((N_BOOT, TOP_K))
    gaps = np.zeros(N_BOOT)
    span34 = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        starts = rng.integers(0, T - BLOCK + 1, size=nblk)
        idx = np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:T]
        Xb = pd.DataFrame(X[idx], columns=stocks)
        Xb = (Xb - Xb.mean()) / Xb.std()
        Db = Xb.cov() + cross_cov(Xb, Xb.shift(1).fillna(0)) + cross_cov(Xb, Xb.shift(1).fillna(0)).T
        eb, Vb = eig_desc(normalise(Db))
        ov_boot[b] = np.abs(np.sum(Vb[:, :TOP_K] * V_dim[:, :TOP_K], axis=0))
        gaps[b] = eb[2] - eb[3]
        # share of the original u3 that stays inside span(u3_b, u4_b)
        span34[b] = np.sqrt((V_dim[:, 2] @ Vb[:, 2]) ** 2 + (V_dim[:, 2] @ Vb[:, 3]) ** 2)
    print(f"\nBlock bootstrap ({N_BOOT} reps, block {BLOCK} days) of the adjusted matrix "
          "(mask omitted: shown above to be a no-op):")
    print("median |u_k(boot) . u_k(full)|: " +
          ", ".join(f"u{k+1}={np.median(ov_boot[:, k]):.3f}" for k in range(TOP_K)))
    print("share of reps with overlap > 0.8: " +
          ", ".join(f"u{k+1}={np.mean(ov_boot[:, k] > 0.8):.2f}" for k in range(TOP_K)))
    print(f"lambda3 - lambda4 bootstrap: median {np.median(gaps):.4f}, "
          f"5-95% [{np.percentile(gaps, 5):.4f}, {np.percentile(gaps, 95):.4f}]")
    print(f"median projection of full-sample u3 onto span(u3,u4) of bootstrap: {np.median(span34):.3f}")

    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("5. VOLUME: NON-TRADING vs UNCHANGED-PRICE ZEROS")
    print("=" * 78)
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(log_r.index)
    print(f"Volume column present; missing on {vol.isna().values.mean() * 100:.2f}% of stock-days, "
          f"zero on {(vol == 0).values.mean() * 100:.2f}%.")
    is_zero = (log_r == 0)
    no_trade = vol.isna() | (vol == 0)
    vrows = []
    for s in stocks:
        z = is_zero[s]
        vrows.append(dict(stock=s, zero_days=int(z.sum()),
                          zero_and_no_volume=int((z & no_trade[s]).sum()),
                          zero_but_traded=int((z & ~no_trade[s]).sum()),
                          nonzero_but_no_volume=int((~z & no_trade[s]).sum()),
                          tfr_volume=100 * (~no_trade[s]).mean(),
                          median_price=float(price[s].median()),
                          tick_over_price_pct=100 * 0.01 / float(price[s].median())))
    vtab = pd.DataFrame(vrows).set_index("stock").sort_values("zero_days", ascending=False)
    vtab["pct_zeros_traded"] = 100 * vtab.zero_but_traded / vtab.zero_days.replace(0, np.nan)
    print(vtab.round(2).to_string())
    tz = vtab.zero_days.sum()
    print(f"\nAll stocks: {tz} zero-return days; {vtab.zero_and_no_volume.sum()} "
          f"({100 * vtab.zero_and_no_volume.sum() / tz:.1f}%) have no recorded volume, "
          f"{vtab.zero_but_traded.sum()} ({100 * vtab.zero_but_traded.sum() / tz:.1f}%) traded with an unchanged price.")
    print("(tick_over_price_pct assumes a KES 0.01 tick; check the NSE tick schedule.)")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    text = buf.getvalue()
    OUT.write_text(text)
    sys.stdout.write(text)
