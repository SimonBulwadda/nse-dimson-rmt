"""
Rerun every result in the paper with the agreed estimator (revision log change #3):
adaptive streak-conditioned Dimson, quiet day = volume below 10% of the stock's
median daily volume, look-back up to 3 days, long-run normalisation (change #6; clean scaling of change #3 superseded).

The paper's procedure is otherwise unchanged: sigma^2 = 1 Marchenko-Pastur bound
(the sigma^2 question is a separate log item), circular-shift permutation test
with 2,000 permutations and seed 42, top-5 loadings by |loading|, IPR thresholds
16 and 8, the "newly visible" rule of returns.ipynb cell 7 part D, and the
illiquidity-adjustment validity test of returns.ipynb cell 8.

Outputs (diagnostics/rerun/):
  results.txt              every number, old vs new
  C_sc_matrix.csv          the new correlation matrix
  permutation_sc.json      Table 1 replacement
  robustness_cutoffs.csv   volume cut-off robustness table
  fig1_spectra.png, fig2_permutation.png, fig3_factor_loadings.png, fig4_illiquidity_delta.png

Run from repo root: python diagnostics/rerun_paper_results.py
"""
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import ROOT, build_returns, eig_desc, load_panel, mp_edges, normalise, upper  # noqa: E402
from streak_lag_analysis import dimson_general  # noqa: E402
from stress_test_adaptive import clean_norm, windows  # noqa: E402

OUTDIR = Path(__file__).resolve().parent / "rerun"
CUTOFF = 0.10
N_PERM = 2000
SEED = 42
TOP = 5
# Change #6: long-run normalisation (divide by each stock's Dimson-adjusted variance).
# It is immune to intraday price averaging; clean_norm (change #3, superseded) is not.
NORM = normalise


def quiet_mask(vol_values, cutoff):
    v = np.nan_to_num(vol_values, nan=0.0)
    med = np.nanmedian(np.where(v > 0, v, np.nan), axis=0)
    return v < cutoff * med


def sc_matrix(X, Q):
    return NORM(dimson_general(X, windows(Q)))


def neff(u):
    return 1.0 / np.sum(u ** 4)


def ipr_class(n, N):
    return "market-wide" if n > N / 2 else ("sector/group" if n > N / 4 else "idiosyncratic")


def top_loadings(u, names, k=TOP):
    idx = np.argsort(-np.abs(u))[:k]
    return [(names[i], float(u[i])) for i in idx]


def main():
    OUTDIR.mkdir(exist_ok=True)
    df = load_panel()
    price, log_r, std_r = build_returns(df)
    T, N = std_r.shape
    Qr = T / N
    X = std_r.values
    names = list(std_r.columns)
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index).values
    QM = quiet_mask(vol, CUTOFF)

    lmin, lmax = mp_edges(1.0, Qr)
    C_raw = np.corrcoef(X.T)
    C_old = pd.read_csv(ROOT / "C_dimson_matrix.csv", index_col=0).values
    C_new = sc_matrix(X, QM)
    pd.DataFrame(C_new, index=names, columns=names).to_csv(OUTDIR / "C_sc_matrix.csv")

    ev_raw, V_raw = eig_desc(C_raw)
    ev_old, V_old = eig_desc(C_old)
    ev_new, V_new = eig_desc(C_new)
    n_raw, n_old, n_new = (int((e > lmax).sum()) for e in (ev_raw, ev_old, ev_new))

    # sign convention: make the largest |loading| positive, as the paper reports
    for V in (V_raw, V_old, V_new):
        for k in range(V.shape[1]):
            if V[np.argmax(np.abs(V[:, k])), k] < 0:
                V[:, k] *= -1

    print("=" * 78)
    print("HEADLINE NUMBERS (abstract, Section 3 opening, Section 3.10, Section 4)")
    print("=" * 78)
    print(f"MP bounds (sigma^2 = 1, Q = {Qr:.2f}): lambda_max {lmax:.4f}, lambda_min {lmin:.4f}  (unchanged)")
    print(f"Quiet days at the {int(CUTOFF*100)}% cut-off: {100*QM.mean():.2f}% of stock-days")
    print(f"Smallest eigenvalue: raw {ev_raw.min():.4f}, old {ev_old.min():.4f}, new {ev_new.min():.4f}")
    rows = [
        ("Signal eigenvalues (> lambda_max)", n_raw, n_old, n_new),
        ("Informativeness ratio %", 100 * n_raw / N, 100 * n_old / N, 100 * n_new / N),
        ("Dominant eigenvalue lambda_1", ev_raw[0], ev_old[0], ev_new[0]),
        ("lambda_1 growth vs raw %", 0.0, 100 * (ev_old[0] / ev_raw[0] - 1), 100 * (ev_new[0] / ev_raw[0] - 1)),
        ("lambda_1 / lambda_max", ev_raw[0] / lmax, ev_old[0] / lmax, ev_new[0] / lmax),
        ("Mean pairwise correlation", upper(C_raw).mean(), upper(C_old).mean(), upper(C_new).mean()),
        ("Mean correlation increase vs raw %", 0.0, 100 * (upper(C_old).mean() / upper(C_raw).mean() - 1),
         100 * (upper(C_new).mean() / upper(C_raw).mean() - 1)),
        ("Informativeness shift vs raw (pp)", 0.0, 100 * (n_old - n_raw) / N, 100 * (n_new - n_raw) / N),
    ]
    print(pd.DataFrame(rows, columns=["quantity", "raw", "old_dimson", "new_sc"]).set_index("quantity").round(4).to_string())

    print("\nFull spectra (Figure 1):")
    spec = pd.DataFrame({"raw": ev_raw, "old_dimson": ev_old, "new_sc": ev_new}, index=range(1, N + 1))
    print(spec.round(4).to_string())

    # ------------------------------------------------------------ permutation
    print("\n" + "=" * 78)
    print(f"TABLE 1: PERMUTATION TEST ({N_PERM} circular shifts, seed {SEED}; quiet indicator shifted with returns)")
    print("=" * 78)
    rng = np.random.default_rng(SEED)
    ranks = max(n_new, n_old) + 1
    null = np.zeros((N_PERM, ranks))
    for p in range(N_PERM):
        sh = rng.integers(1, T, size=N)
        Xp = np.column_stack([np.roll(X[:, j], sh[j]) for j in range(N)])
        Qp = np.column_stack([np.roll(QM[:, j], sh[j]) for j in range(N)])
        null[p] = eig_desc(sc_matrix(Xp, Qp))[0][:ranks]
    old_perm = json.loads((ROOT / "permutation_test_results.json").read_text())["eigenvalue_tests"]
    old_p = {d["rank"]: (d["observed"], d["p_value"]) for d in old_perm}
    perm_rows = []
    for r in range(ranks):
        pv = float(np.mean(null[:, r] >= ev_new[r]))
        perm_rows.append(dict(rank=r + 1, observed=float(ev_new[r]), null_mean=float(null[:, r].mean()),
                              null_95=float(np.percentile(null[:, r], 95)), null_99=float(np.percentile(null[:, r], 99)),
                              p_value=pv, signal_by_mp=bool(ev_new[r] > lmax),
                              old_observed=old_p.get(r + 1, (np.nan,))[0], old_p=old_p.get(r + 1, (None, np.nan))[1]))
    pt = pd.DataFrame(perm_rows).set_index("rank")
    print(pt.round(4).to_string())
    (OUTDIR / "permutation_sc.json").write_text(json.dumps(perm_rows, indent=2))
    sig01 = [r["rank"] for r in perm_rows if r["signal_by_mp"] and r["p_value"] < 0.01]
    sig05 = [r["rank"] for r in perm_rows if r["signal_by_mp"] and 0.01 <= r["p_value"] < 0.05]
    nsig = [r["rank"] for r in perm_rows if r["signal_by_mp"] and r["p_value"] >= 0.05]
    print(f"MP signals significant at p<0.01: {sig01}; at p<0.05 only: {sig05}; not significant: {nsig}")
    print("Note: p = 0.000 means no permutation reached the observed value; report as p < 0.0005.")

    # ------------------------------------------------------------ factors
    print("\n" + "=" * 78)
    print("SECTIONS 3.2-3.6: FACTOR LOADINGS AND EFFECTIVE N")
    print("=" * 78)
    def describe(label, ev, V, n):
        out = {}
        for k in range(n):
            u = V[:, k]
            ne = neff(u)
            tl = top_loadings(u, names, 8)
            out[k + 1] = dict(l=ev[k], neff=ne, cls=ipr_class(ne, N), top=tl)
            print(f"{label} factor {k+1}: lambda = {ev[k]:.4f}, N_eff = {ne:.1f} ({ipr_class(ne, N)})")
            print("    top 8 by |loading|: " + ", ".join(f"{s} {v:+.2f}" for s, v in tl))
        return out
    f_raw = describe("RAW", ev_raw, V_raw, n_raw)
    f_old = describe("OLD DIMSON", ev_old, V_old, n_old)
    f_new = describe("NEW SC", ev_new, V_new, n_new)
    ov = np.abs(V_old[:, :max(n_old, n_new)].T @ V_new[:, :max(n_old, n_new)])
    print("\nOverlap |u_old_k . u_new_m| (rows old factors, cols new factors):")
    print(pd.DataFrame(ov, index=[f"old{k+1}" for k in range(ov.shape[0])],
                       columns=[f"new{k+1}" for k in range(ov.shape[1])]).round(3).to_string())

    # newly visible: top-5 of factors beyond the raw count, not in raw top-5 (returns.ipynb cell 7 part D)
    def top5set(V, ks):
        s = set()
        for k in ks:
            s.update(n for n, _ in top_loadings(V[:, k], names, TOP))
        return s
    raw_set = top5set(V_raw, range(n_raw))
    old_vis = sorted(top5set(V_old, range(n_raw, n_old)) - raw_set)
    new_vis = sorted(top5set(V_new, range(n_raw, n_new)) - raw_set)
    print(f"\nNewly visible stocks (old): {len(old_vis)} {old_vis}")
    print(f"Newly visible stocks (new): {len(new_vis)} {new_vis}")

    # ------------------------------------------------------------ validity test
    print("\n" + "=" * 78)
    print("VALIDITY TEST (Equations 13-14, Figure 4)")
    print("=" * 78)
    phi_zero = (log_r.values == 0).mean(axis=0)
    phi_vol = QM.mean(axis=0)
    def delta(C):
        d = np.abs(C - C_raw)
        return np.array([np.mean(np.delete(d[i], i)) for i in range(N)])
    d_old, d_new = delta(C_old), delta(C_new)
    vt = pd.DataFrame({"phi_zero_pct": 100 * phi_zero, "phi_quiet_vol_pct": 100 * phi_vol,
                       "delta_old": d_old, "delta_new": d_new}, index=names).sort_values("phi_zero_pct", ascending=False)
    print(vt.round(4).to_string())
    print(f"r(phi_zero, delta_old) = {np.corrcoef(phi_zero, d_old)[0,1]:.4f}  (paper: -0.4151)")
    print(f"r(phi_zero, delta_new) = {np.corrcoef(phi_zero, d_new)[0,1]:.4f}")
    print(f"r(phi_quiet_volume, delta_new) = {np.corrcoef(phi_vol, d_new)[0,1]:.4f}  (E2: volume-based measure)")
    print(f"Largest delta: old {names[int(np.argmax(d_old))]} {d_old.max():.4f}; new {names[int(np.argmax(d_new))]} {d_new.max():.4f}")
    mid = (phi_zero >= 0.15) & (phi_zero <= 0.25)
    print(f"Mean delta_new for 15-25% zero-return stocks: {d_new[mid].mean():.4f}; others: {d_new[~mid].mean():.4f}")

    # ------------------------------------------------------------ robustness
    print("\n" + "=" * 78)
    print("ROBUSTNESS: VOLUME CUT-OFF")
    print("=" * 78)
    rng2 = np.random.default_rng(7)
    C1 = NORM(dimson_general(X, {1: np.ones_like(X)}))
    rob = []
    for label, c in [("no trades", 0.0), ("5%", 0.05), ("10% (main)", 0.10), ("15%", 0.15), ("20%", 0.20), ("25%", 0.25), ("50%", 0.50)]:
        Qc = (np.nan_to_num(vol, nan=0.0) == 0) if c == 0 else quiet_mask(vol, c)
        W = windows(Qc)
        C = NORM(dimson_general(X, W))
        ev = eig_desc(C)[0]
        gain = upper(C).mean() - upper(C1).mean()
        pg = []
        for _ in range(300):
            Wp = {1: np.ones_like(X), 2: np.zeros_like(X), 3: np.zeros_like(X)}
            for j in range(N):
                idx = rng2.permutation(np.arange(3, T))
                Wp[2][idx[:int(W[2][:, j].sum())], j] = 1
                Wp[3][idx[:int(W[3][:, j].sum())], j] = 1
            pg.append(upper(NORM(dimson_general(X, Wp))).mean() - upper(C1).mean())
        rob.append(dict(cutoff=label, quiet_days_pct=100 * Qc.mean(), signals=int((ev > lmax).sum()),
                        lambda1=ev[0], lambda2=ev[1], lambda3=ev[2], lambda4=ev[3], lambda5=ev[4],
                        mean_corr=upper(C).mean(), min_eig=ev.min(), random_days_do_as_well=float(np.mean(np.array(pg) >= gain))))
    rt = pd.DataFrame(rob).set_index("cutoff")
    rt.to_csv(OUTDIR / "robustness_cutoffs.csv")
    print(rt.round(4).to_string())

    # ------------------------------------------------------------ figures
    x = np.arange(1, N + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, ev_raw, "o-", label="Raw Pearson", color="#4C72B0")
    ax.plot(x, ev_new, "s-", label="Streak-conditioned Dimson", color="#DD8452")
    ax.axhline(lmax, ls="--", color="k", lw=1.2, label=f"MP λmax = {lmax:.4f}")
    ax.set_xlabel("Eigenvalue rank"); ax.set_ylabel("Eigenvalue"); ax.legend(); ax.set_title("Eigenvalue spectra, N = 32, T = 1,235")
    fig.tight_layout(); fig.savefig(OUTDIR / "fig1_spectra.png", dpi=200); plt.close(fig)

    k = n_new + 1
    fig, axes = plt.subplots(1, k, figsize=(3 * k, 3), sharey=False)
    for r in range(k):
        axes[r].hist(null[:, r], bins=40, color="#999999")
        axes[r].axvline(ev_new[r], color="#C44E52", lw=2)
        axes[r].set_title(f"λ{r+1}: p = {perm_rows[r]['p_value']:.3f}")
    fig.tight_layout(); fig.savefig(OUTDIR / "fig2_permutation.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, n_new, figsize=(3.2 * n_new, 6), sharey=True)
    axes = np.atleast_1d(axes)
    order = np.argsort(names)
    for kk in range(n_new):
        axes[kk].barh(np.array(names)[order], V_new[order, kk], color=np.where(V_new[order, kk] >= 0, "#4C72B0", "#C44E52"))
        axes[kk].set_title(f"Factor {kk+1} (λ = {ev_new[kk]:.2f})")
        axes[kk].axvline(0, color="k", lw=0.8)
    fig.tight_layout(); fig.savefig(OUTDIR / "fig3_factor_loadings.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(100 * phi_vol, d_new, color="#DD8452")
    for i, s in enumerate(names):
        ax.annotate(s, (100 * phi_vol[i], d_new[i]), fontsize=7)
    ax.set_xlabel("Quiet days (volume below 10% of median), %"); ax.set_ylabel("Mean |Δ correlation| vs raw")
    fig.tight_layout(); fig.savefig(OUTDIR / "fig4_illiquidity_delta.png", dpi=200); plt.close(fig)
    print("\nFigures written to diagnostics/rerun/.")


if __name__ == "__main__":
    OUTDIR.mkdir(exist_ok=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    (OUTDIR / "results.txt").write_text(buf.getvalue())
    sys.stdout.write(buf.getvalue())
