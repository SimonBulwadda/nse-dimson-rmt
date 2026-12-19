"""
Problem 4 (revision log #10): full-spectrum Figure 1 and the numbers behind the
rewritten Section 3 wording. Raw vs agreed Dimson matrix (#3, #4, #6), with both
Marchenko-Pastur conventions (sigma^2 = 1 and 1 - lambda_1/N), upper and lower edges.
Run from repo root: python diagnostics/fig1_full_spectrum.py
"""
import sys
from pathlib import Path
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from referee_diagnostics import build_returns, eig_desc, load_panel, mp_edges, normalise, upper  # noqa: E402
from rerun_paper_results import CUTOFF, quiet_mask  # noqa: E402
from signal_count_stability import sc_raw  # noqa: E402

OUT = Path(__file__).resolve().parent / "rerun"
df = load_panel()
_, log_r, std_r = build_returns(df)
T, N = std_r.shape
q = T / N
X = std_r.values
vol = df.pivot(index="Date", columns="Code", values="Volume").reindex(std_r.index).values
C_raw = np.corrcoef(X.T)
C_new = normalise(sc_raw(X, quiet_mask(vol, CUTOFF)))
er, en = eig_desc(C_raw)[0], eig_desc(C_new)[0]
lo1, hi1 = mp_edges(1.0, q)
lines = []
p = lines.append
p(f"Trace raw {np.trace(C_raw):.4f}, Dimson {np.trace(C_new):.4f}; sum of eigenvalues raw {er.sum():.4f}, Dimson {en.sum():.4f}")
p(f"Diagonal: raw all 1 {np.allclose(np.diag(C_raw), 1)}, Dimson all 1 {np.allclose(np.diag(C_new), 1)}")
p(f"MP sigma2=1: lambda_min {lo1:.4f}, lambda_max {hi1:.4f}")
for lab, e in (("raw", er), ("Dimson", en)):
    lo2, hi2 = mp_edges(1 - e[0] / N, q)
    p(f"{lab}: sigma2=1-l1/N = {1 - e[0]/N:.4f}, edges {lo2:.4f} / {hi2:.4f}")
    p(f"  above upper (s2=1) {int((e > hi1).sum())}, below lower (s2=1) {int((e < lo1).sum())}, below lower (s2 adj) {int((e < lo2).sum())}")
    p(f"  lambda_1 {e[0]:.4f} = {e[0]/hi1:.2f} x MP upper; smallest {e[-1]:.4f}")
diff = en - er
p(f"Ranks that rise: {list(np.where(diff > 0)[0] + 1)}; ranks that fall: {list(np.where(diff < 0)[0] + 1)}")
p(f"lambda_1 growth {100*(en[0]/er[0]-1):.2f}%; raw lambda_1 is {100*er[0]/en[0]:.1f}% of Dimson")
mr, mn = upper(C_raw).mean(), upper(C_new).mean()
p(f"Mean correlation raw {mr:.4f}, Dimson {mn:.4f}, growth {100*(mn/mr-1):.2f}%; raw is {100*mr/mn:.1f}% of Dimson, hidden share {100*(1-mr/mn):.1f}%")
p(f"Share of zero returns: {100*(log_r.values == 0).mean():.2f}%")
p(f"MP sigma2=1 check: Nigeria Q=12.43 -> {mp_edges(1, 12.43)[1]:.3f}; JSE Q=32.77 -> {mp_edges(1, 32.77)[1]:.3f}")
p("\nFull spectra:")
p(pd.DataFrame({"raw": er.round(4), "Dimson": en.round(4), "change": diff.round(4)}, index=range(1, N + 1)).to_string())
txt = "\n".join(lines)
(OUT / "fig1_full_spectrum_numbers.txt").write_text(txt)
print(txt)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
r = np.arange(1, N + 1)
ax.plot(r, er, "o-", color="#1f77b4", ms=4, label="Raw")
ax.plot(r, en, "s-", color="#2ca02c", ms=4, label="Dimson-adjusted")
ax.axhspan(lo1, hi1, color="0.85", alpha=0.6, label=f"MP noise band, σ² = 1 ({lo1:.2f} to {hi1:.2f})")
lo2, hi2 = mp_edges(1 - en[0] / N, q)
ax.axhline(hi2, color="0.3", ls=":", lw=1, label=f"MP upper edge, σ² = 1 − λ₁/N (Dimson, {hi2:.2f})")
ax.set_yscale("log")
ax.set_yticks([0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0])
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Eigenvalue rank")
ax.set_ylabel("Eigenvalue (log scale)")
ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
ax.legend(frameon=False, fontsize=8)
ax.set_title("Full eigenvalue spectrum, raw vs Dimson-adjusted (sum fixed at N = 32)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig1_full_spectrum.png", dpi=200)
