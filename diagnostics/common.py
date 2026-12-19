"""
Shared building blocks for the revised paper (agreed estimator, revision log #3, #4, #6).

Data: NSE_master_cleaned.csv (built by main.ipynb cell 1).
Estimator: adaptive, volume-conditioned Dimson lead-lag matrix.
  quiet day   q_j(t) = 1 if volume < 10% of the stock's median volume
  streak      s_j(t) = consecutive quiet days
  look-back   L_j(t) = min(s_j(t-1) + 1, 3)
  matrix      D = same-day + lagged cross terms up to L_j(t); C = D / sqrt(D_ii D_jj)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAXLAG = 3
CUTOFF = 0.10
BLOCK = 20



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


def standardise(R):
    return (R - R.mean(0)) / R.std(0, ddof=1)


def quiet_mask(vol_values, cutoff):
    v = np.nan_to_num(vol_values, nan=0.0)
    med = np.nanmedian(np.where(v > 0, v, np.nan), axis=0)
    return v < cutoff * med


def sc_matrix(X, Q):
    return normalise(dimson_general(X, windows(Q)))


def sc_raw(X, Q):
    """Unnormalised adaptive Dimson matrix."""
    return dimson_general(X, windows(Q))


def shift(A, sh):
    return np.column_stack([np.roll(A[:, j], sh[j]) for j in range(A.shape[1])])


def block_flip(A, rng, block=BLOCK):
    T, N = A.shape
    nb = int(np.ceil(T / block))
    sg = rng.choice([-1.0, 1.0], size=(nb, N))
    return A * np.repeat(sg, block, axis=0)[:T]
