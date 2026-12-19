"""
Problem 3: how many factors are real, and which ones are stable.

Uses the agreed estimator (revision log #3, #4, #6): adaptive streak-conditioned
Dimson, quiet day = volume below 10% of the stock's median, look-back up to 3
days, long-run normalisation.

Part A  Factor counts under every convention, raw vs paper's old matrix vs new:
        MP sigma^2 = 1 (paper), MP sigma^2 = 1 - lambda_1/N (Plerou et al. 2002,
        Referee 1 point a), the same with a Tracy-Widom 95% margin (Johnstone 2001,
        Referee 1 point d), the Laloux iteration, and the paper's rank-wise
        permutation test with and without a Holm correction (Referee 1 point c).
Part B  Proposed rule: sequential (deflated) randomisation test. At step k the
        first k-1 factors are removed, and the largest remaining eigenvalue is
        compared with the same quantity after each stock's residual is multiplied
        by independent random signs in 20-day blocks. Sign flips destroy links
        between stocks but keep every stock's volatility pattern, the timing of
        calm and turbulent periods common to all stocks, quiet days and (within
        blocks) own autocorrelation. Circular shifts do not keep common
        volatility timing, and Part D shows that this makes them too lenient.
        The null keeps the removed factors (Referee 1 point b), the noise level
        is set by the data (point a), one eigenvalue is tested per step and
        testing stops at the first failure (point c). Cf. Buja & Eyuboglu (1992);
        Dobriban & Owen (2019).
Part D  Simulation check of every counting rule on fake data with a known number
        of factors, fat tails and common volatility swings.
Part C  Stability: moving-block bootstrap (20-day blocks) of eigenvalues and
        eigenvectors; overlap with the full-sample eigenvectors; eigenvalue gaps
        vs bootstrap spread (North et al. 1982 rule of thumb); split-sample
        overlaps (first half vs second half).

Run from repo root: python diagnostics/signal_count_stability.py
"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import ROOT, build_returns, eig_desc, load_panel, mp_edges, normalise  # noqa: E402
from streak_lag_analysis import dimson_general  # noqa: E402
from stress_test_adaptive import windows  # noqa: E402
from rerun_paper_results import CUTOFF, quiet_mask  # noqa: E402

OUT = Path(__file__).resolve().parent / "signal_count_stability_output.txt"
N_PERM = 1000
N_BOOT = 500
BLOCK = 20
SEED = 42
MAXK = 8
N_SIM = 20
N_SIM_PERM = 200
TW95 = 0.9793  # 95% quantile of the Tracy-Widom (beta = 1) law


def sc_raw(X, Q):
    """Unnormalised adaptive Dimson matrix."""
    return dimson_general(X, windows(Q))


def tw_edge(sigma2, T, N):
    a = np.sqrt(T - 1) + np.sqrt(N)
    mu = a ** 2 / T
    s = a * (1 / np.sqrt(T - 1) + 1 / np.sqrt(N)) ** (1 / 3) / T
    return sigma2 * (mu + TW95 * s)


def shift(A, sh):
    return np.column_stack([np.roll(A[:, j], sh[j]) for j in range(A.shape[1])])


def block_flip(A, rng, block=BLOCK):
    T, N = A.shape
    nb = int(np.ceil(T / block))
    sg = rng.choice([-1.0, 1.0], size=(nb, N))
    return A * np.repeat(sg, block, axis=0)[:T]


def deflated_test(X, Q, rng, dimson=True, n_perm=N_PERM, maxk=MAXK, alpha=0.05):
    """Sequential randomisation test (Part B). Returns per-step table and count."""
    T, N = X.shape
    if dimson:
        D = sc_raw(X, Q)
        build = lambda A: sc_raw(A, Q)  # noqa: E731
    else:
        D = X.T @ X / (T - 1)
        build = lambda A: A.T @ A / (T - 1)  # noqa: E731
    U = eig_desc(normalise(D))[1]
    Y = X / np.sqrt(np.diag(D))
    rows, count, stopped = [], 0, False
    for k in range(1, maxk + 1):
        P = np.eye(N) - U[:, : k - 1] @ U[:, : k - 1].T
        Yr = Y @ P
        obs = eig_desc(P @ build(Yr) @ P)[0][0]
        nl = np.array([eig_desc(P @ build(block_flip(Yr, rng) @ P) @ P)[0][0] for _ in range(n_perm)])
        pv = float(np.mean(nl >= obs))
        if not stopped and pv < alpha:
            count += 1
        else:
            stopped = True
        rows.append(dict(step=k, factors_removed=k - 1, largest_left=round(obs, 4), null_mean=round(nl.mean(), 4),
                         null_95=round(np.percentile(nl, 95), 4), p=round(pv, 3)))
    return rows, count


def holm(pvals, alpha=0.05):
    order = np.argsort(pvals)
    m = len(pvals)
    keep = np.zeros(m, bool)
    for i, idx in enumerate(order):
        if pvals[idx] <= alpha / (m - i):
            keep[idx] = True
        else:
            break
    return keep


def main():
    df = load_panel()
    _, _, std_r = build_returns(df)
    T, N = std_r.shape
    q = T / N
    X = std_r.values
    names = list(std_r.columns)
    vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index).values
    QM = quiet_mask(vol, CUTOFF)
    rng = np.random.default_rng(SEED)

    D = sc_raw(X, QM)
    C_new = normalise(D)
    C_raw = np.corrcoef(X.T)
    C_old = pd.read_csv(ROOT / "C_dimson_matrix.csv", index_col=0).values
    mats = {"raw": C_raw, "old (paper)": C_old, "new (#6)": C_new}
    ev = {k: eig_desc(m)[0] for k, m in mats.items()}
    ev_new, U_new = eig_desc(C_new)

    # ---------------------------------------------------------------- Part A
    print("=" * 78)
    print("PART A. FACTOR COUNTS UNDER EACH CONVENTION")
    print("=" * 78)
    rows = {}
    _, l1 = mp_edges(1.0, q)
    for k, e in ev.items():
        s2 = 1 - e[0] / N
        _, l2 = mp_edges(s2, q)
        l3 = tw_edge(s2, T, N)
        # Laloux iteration
        kk, path = 1, []
        for _ in range(10):
            s2i = 1 - e[:kk].sum() / N
            _, li = mp_edges(s2i, q)
            kn = int((e > li).sum())
            path.append(kn)
            if kn == kk:
                break
            kk = kn
        rows[k] = {
            "MP sigma2=1 (paper), edge %.3f" % l1: int((e > l1).sum()),
            "MP sigma2=1-l1/N": int((e > l2).sum()),
            "  edge used": round(l2, 3),
            "MP sigma2=1-l1/N + Tracy-Widom 95%": int((e > l3).sum()),
            "  edge used ": round(l3, 3),
            "Laloux iteration path": "->".join(map(str, path)) + ("" if len(path) < 10 and path[-1] == kk else " (no fixed point)"),
        }
    print(pd.DataFrame(rows).to_string())
    print("\nTop 8 eigenvalues:")
    print(pd.DataFrame({k: np.round(e[:8], 4) for k, e in ev.items()}, index=range(1, 9)).to_string())

    # rank-wise permutation (paper's test), new matrix
    null = np.zeros((N_PERM, MAXK))
    for p in range(N_PERM):
        sh = rng.integers(1, T, size=N)
        null[p] = eig_desc(normalise(sc_raw(shift(X, sh), shift(QM, sh))))[0][:MAXK]
    p_rank = np.array([np.mean(null[:, r] >= ev_new[r]) for r in range(MAXK)])
    p_max = np.array([np.mean(null[:, 0] >= ev_new[r]) for r in range(MAXK)])
    signal_mp = ev_new[:MAXK] > l1
    hk = holm(np.where(signal_mp, p_rank, 1.0))
    print(f"\nPaper's rank-wise permutation test on the new matrix ({N_PERM} shifts):")
    tab = pd.DataFrame({
        "lambda": ev_new[:MAXK].round(4),
        "above MP(1)": signal_mp,
        "p rank-wise": p_rank.round(3),
        "sig 5%": (p_rank < 0.05) & signal_mp,
        "sig after Holm": hk,
        "p vs null max": p_max.round(3),
    }, index=range(1, MAXK + 1))
    print(tab.to_string())

    # ---------------------------------------------------------------- Part B
    print("\n" + "=" * 78)
    print("PART B. PROPOSED RULE: SEQUENTIAL (DEFLATED) SIGN-FLIP TEST")
    print("=" * 78)
    seq, n_seq = deflated_test(X, QM, rng, dimson=True)
    print(pd.DataFrame(seq).set_index("step").to_string())
    print(f"\nNew matrix: factors found (stop at first p >= 0.05): {n_seq}")
    seq_r, n_seq_raw = deflated_test(X, QM, rng, dimson=False)
    print("Raw matrix, same rule: p by step", [r["p"] for r in seq_r], f"-> {n_seq_raw} factors")

    # ---------------------------------------------------------------- Part C
    print("\n" + "=" * 78)
    print(f"PART C. STABILITY: {N_BOOT} moving-block bootstraps ({BLOCK}-day blocks), new matrix")
    print("=" * 78)
    K = 7
    nb = int(np.ceil(T / BLOCK))
    lam_b = np.zeros((N_BOOT, K))
    ov_b = np.zeros((N_BOOT, K))
    sub34 = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        starts = rng.integers(0, T - BLOCK + 1, size=nb)
        idx = np.concatenate([np.arange(s0, s0 + BLOCK) for s0 in starts])[:T]
        e_b, V_b = eig_desc(normalise(sc_raw(X[idx], QM[idx])))
        lam_b[b] = e_b[:K]
        ov_b[b] = np.abs(np.sum(U_new[:, :K] * V_b[:, :K], axis=0))
        # how well the 2-dimensional space of factors 3+4 is recovered
        sub34[b] = np.linalg.svd(U_new[:, 2:4].T @ V_b[:, 2:4], compute_uv=False).min()
    sd = lam_b.std(0)
    gaps = -np.diff(ev_new[: K + 1])
    st = pd.DataFrame({
        "lambda": ev_new[:K].round(4),
        "boot sd": sd.round(3),
        "gap to next": gaps[:K].round(3),
        "gap / sd": (gaps[:K] / sd).round(2),
        "overlap median": np.median(ov_b, 0).round(3),
        "overlap 10th pct": np.percentile(ov_b, 10, 0).round(3),
        "share boot > 0.8": (ov_b > 0.8).mean(0).round(2),
    }, index=range(1, K + 1))
    print(st.to_string())
    print(f"\nFactors 3 and 4 taken together as a pair: smallest principal cosine, median {np.median(sub34):.3f}, "
          f"10th pct {np.percentile(sub34, 10):.3f}")

    # split sample
    h = T // 2
    halves = [(0, h), (h, T)]
    Uh = []
    for a, z in halves:
        Xh = X[a:z]
        Xh = (Xh - Xh.mean(0)) / Xh.std(0, ddof=1)
        Uh.append(eig_desc(normalise(sc_raw(Xh, QM[a:z])))[1])
    ovh = [abs(Uh[0][:, k] @ Uh[1][:, k]) for k in range(K)]
    ovf = [[abs(U_new[:, k] @ Uh[i][:, k]) for k in range(K)] for i in range(2)]
    print("\nSplit sample (first half vs second half, about 2.5 years each):")
    print(pd.DataFrame({"half1 vs half2": np.round(ovh, 3), "full vs half1": np.round(ovf[0], 3),
                        "full vs half2": np.round(ovf[1], 3)}, index=range(1, K + 1)).to_string())


    # ---------------------------------------------------------------- Part D
    print("\n" + "=" * 78)
    print(f"PART D. SIMULATION: does each rule find the right number of factors? ({N_SIM} fake data sets each)")
    print("=" * 78)
    print("Fake data: T and N as in the paper, fat-tailed noise (t, 4 d.o.f.), volatility that rises and falls")
    print("for all stocks together, a market factor, plus (case B) two weak sector factors on 8 stocks each.")
    Q0 = np.zeros((T, N), bool)
    res = {}
    for case, truth in (("A: 1 true factor", 1), ("B: 3 true factors", 3)):
        counts = {r: [] for r in ("MP sigma2=1", "MP sigma2=1-l1/N", "circular-shift rank-wise", "sign-flip sequential")}
        for _ in range(N_SIM):
            f = rng.standard_normal(T)
            b = rng.uniform(0.3, 0.7, N)
            vol = np.exp(np.cumsum(rng.standard_normal(T)) * 0.05)
            Z = np.outer(f, b) + rng.standard_t(4, (T, N)) / np.sqrt(2)
            if truth == 3:
                g = rng.standard_normal((T, 2))
                L = np.zeros((N, 2)); L[:8, 0] = 0.45; L[8:16, 1] = 0.45
                Z = Z + g @ L.T
            Z = Z * (vol / vol.mean())[:, None]
            Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
            e = eig_desc(normalise(sc_raw(Z, Q0)))[0]
            counts["MP sigma2=1"].append(int((e > l1).sum()))
            counts["MP sigma2=1-l1/N"].append(int((e > mp_edges(1 - e[0] / N, q)[1]).sum()))
            nl = np.array([eig_desc(normalise(sc_raw(shift(Z, sh), Q0)))[0][:MAXK]
                           for sh in (rng.integers(1, T, size=N) for _ in range(N_SIM_PERM))])
            pr = [np.mean(nl[:, r] >= e[r]) for r in range(MAXK)]
            counts["circular-shift rank-wise"].append(int(sum((pr[r] < 0.05) and (e[r] > l1) for r in range(MAXK))))
            counts["sign-flip sequential"].append(deflated_test(Z, Q0, rng, n_perm=N_SIM_PERM, maxk=6)[1])
        res[case] = {r: f"right {np.mean(np.array(v) == truth):.0%}, mean {np.mean(v):.1f}" for r, v in counts.items()}
    print(pd.DataFrame(res).to_string())

    print("\nTop loadings of the stable factors (for labelling):")
    for k in range(3):
        u = U_new[:, k] * np.sign(U_new[np.argmax(np.abs(U_new[:, k])), k])
        top = np.argsort(-np.abs(u))[:6]
        print(f"  F{k+1}: " + ", ".join(f"{names[i]} {u[i]:+.2f}" for i in top))


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    OUT.write_text(buf.getvalue())
    print(buf.getvalue())
