"""
Direct check of what the correction claims: correlations measured on longer-horizon
returns (weekly, fortnightly, monthly), where a one- or two-day delay in price
reaction matters little, should match the Dimson estimate from daily data and
exceed the raw daily estimate (Lo & MacKinlay 1990; Epps 1979).
Non-overlapping h-day sums of daily log returns; to reduce noise, every one of the
h possible starting days is used and the results are averaged.
Run from repo root: python diagnostics/horizon_correlation_check.py [paper|corrected]
"""
import os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import eig_desc, load_panel, normalise, upper  # noqa: E402
from common import dimson_general  # noqa: E402
from common import CUTOFF, quiet_mask  # noqa: E402
from robustness_checks import build_panel, panel_arrays, standardise, windows_cap

DATA = sys.argv[1] if len(sys.argv) > 1 else "corrected"
df = load_panel() if DATA == "paper" else build_panel(0.80)
lr, vv = panel_arrays(df)
L, V = lr.values, vv.values
T, N = L.shape
X = standardise(L)
Cr = np.corrcoef(X.T)
Cd = normalise(dimson_general(X, windows_cap(quiet_mask(V, CUTOFF), 3)))
rows = {"daily raw": (upper(Cr).mean(), eig_desc(Cr)[0][0], T),
        "daily Dimson (agreed)": (upper(Cd).mean(), eig_desc(Cd)[0][0], T)}
for h in (2, 5, 10, 21):
    mc, l1 = [], []
    for off in range(h):
        n = (T - off) // h
        R = L[off: off + n * h].reshape(n, h, N).sum(1)
        C = np.corrcoef(R.T)
        mc.append(upper(C).mean()); l1.append(eig_desc(C)[0][0])
    rows[f"{h}-day returns"] = (np.mean(mc), np.mean(l1), (T // h))
out = pd.DataFrame(rows, index=["mean pairwise correlation", "lambda_1", "observations"]).T
out["mean corr vs daily raw"] = (out["mean pairwise correlation"] / rows["daily raw"][0]).round(2)
txt = f"DATA: {DATA}\n" + out.round(4).to_string()
txt += ("\nNote: lambda_1 from longer-horizon returns is inflated by noise when observations are few "
        "(monthly: about 58), so mean correlation is the cleaner comparison.")
(Path(__file__).resolve().parents[1] / "results" / f"horizon_correlation_check_{DATA}_output.txt").write_text(txt)
print(txt)
