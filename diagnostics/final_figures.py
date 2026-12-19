"""
Final figures for the revised paper (revision log #16; numbering as in markup v13).
Figure 2: loadings of factors 1 and 2 of the Dimson-adjusted matrix.
Figure 3: measured price delay vs mean absolute correlation shift.
Figure 1 is diagnostics/fig1_full_spectrum.py (copied unchanged).
Run from repo root: python diagnostics/final_figures.py
"""
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import build_returns, eig_desc, load_panel, normalise  # noqa: E402
from streak_lag_analysis import dimson_general  # noqa: E402
from stress_test_adaptive import windows  # noqa: E402
from rerun_paper_results import quiet_mask, CUTOFF  # noqa: E402

OUT = Path("/mnt/project-files/figures_final")
OUT.mkdir(parents=True, exist_ok=True)
POS, NEG, INK, INK2, GRID = "#257de0", "#ec4647", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})

df = load_panel()
price, log_r, std_r = build_returns(df)
X = std_r.values
names = list(std_r.columns)
vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index)
Q = quiet_mask(vol.values, CUTOFF)
Cr = np.corrcoef(X.T)
Ca = normalise(dimson_general(X, windows(Q)))
ev, V = eig_desc(Ca)
notes = []

# ---------------- Figure 2: loadings of factors 1 and 2 ----------------
U = np.column_stack([V[:, k] * np.sign(V[:, k].sum()) for k in (0, 1)])
order = np.argsort(U[:, 0])
fig, axes = plt.subplots(1, 2, figsize=(7.2, 6.4), sharey=True)
for k, ax in enumerate(axes):
    u = U[order, k]
    y = np.arange(len(u))
    ax.barh(y, u, height=0.72, color=[POS if v >= 0 else NEG for v in u], edgecolor="white", linewidth=1)
    ax.axvline(0, color=INK2, lw=0.8)
    for yi, v in zip(y, u):
        if abs(v) > 0.20:
            ax.text(v + (0.012 if v > 0 else -0.012), yi, f"{v:+.2f}", va="center",
                    ha="left" if v > 0 else "right", fontsize=7, color=INK)
    ax.set_xlim(-0.48, 0.48)
    ax.set_title(f"Factor {k+1} (λ{k+1} = {ev[k]:.2f})", fontsize=10, color=INK)
    ax.set_xlabel("Loading")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_yticks(np.arange(len(names)))
axes[0].set_yticklabels([names[i] for i in order], fontsize=7.5)
fig.tight_layout()
fig.savefig(OUT / "figure2_factor_loadings.png", dpi=300)
plt.close(fig)
notes.append(f"Figure 2: lambda1 {ev[0]:.4f}, lambda2 {ev[1]:.4f}; labelled |loading| > 0.20: "
             + "; ".join(f"F{k+1} " + ", ".join(f"{names[i]} {U[i,k]:+.2f}" for i in np.argsort(-np.abs(U[:, k])) if abs(U[i, k]) > 0.20) for k in (0, 1)))

# ---------------- Figure 3: measured delay vs adjustment ----------------
D = np.abs(Ca - Cr)
np.fill_diagonal(D, np.nan)
d = np.nanmean(D, 1)
m = X.mean(1)
delay = np.array([np.corrcoef(X[1:, i], m[:-1])[0, 1] for i in range(len(names))])
r = np.corrcoef(delay, d)[0, 1]
b1, b0 = np.polyfit(delay, d, 1)
fig, ax = plt.subplots(figsize=(6.0, 4.2))
xs = np.linspace(delay.min() - 0.01, delay.max() + 0.01, 50)
ax.plot(xs, b0 + b1 * xs, color=INK2, lw=1.2, ls="--", zorder=1)
ax.scatter(delay, d, s=46, color=POS, edgecolor="white", linewidth=1.5, zorder=2)
lab = set(np.argsort(-d)[:4]) | set(np.argsort(d)[:3]) | set(np.argsort(-delay)[:2])
LEFT = {"FTGH"}
for i in lab:
    left = names[i] in LEFT
    ax.annotate(names[i], (delay[i], d[i]), xytext=(-6 if left else 6, 3), textcoords="offset points",
                ha="right" if left else "left", fontsize=7.5, color=INK)
ax.text(0.03, 0.95, f"r = {r:+.2f}", transform=ax.transAxes, fontsize=9, color=INK, va="top")
ax.set_xlabel("Measured price delay: correlation with previous day's market return")
ax.set_ylabel("Mean absolute correlation shift (Δᵢ)")
ax.grid(color=GRID, lw=0.6)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "figure3_delay_vs_shift.png", dpi=300)
plt.close(fig)
notes.append(f"Figure 3: r = {r:+.4f}; slope {b1:.4f}; delay range {delay.min():.3f} to {delay.max():.3f}; "
             f"shift range {d.min():.3f} to {d.max():.3f}; labelled: " + ", ".join(names[i] for i in sorted(lab)))

# ---------------- Figure 1: copy ----------------
src = Path(__file__).resolve().parent / "rerun" / "fig1_full_spectrum.png"
shutil.copy(src, OUT / "figure1_full_spectrum.png")
notes.append("Figure 1: copied from diagnostics/rerun/fig1_full_spectrum.png (post-#12 data).")
txt = "\n".join(notes)
(OUT / "figure_numbers.txt").write_text(txt + "\n")
print(txt)
