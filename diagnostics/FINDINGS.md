# Referee diagnostics: findings (revision step 1)

All numbers come from `diagnostics/referee_diagnostics.py` (full output in
`referee_diagnostics_output.txt`). The script rebuilds the raw and Dimson
matrices exactly as `returns.ipynb` cell 0 does and reproduces the saved CSVs to
machine precision (max difference 4e-16). Nothing in the method or the paper has
been changed.

## Verdict on the headline results

| Claim in the paper | Status |
|---|---|
| Streak-conditioned (T+3) indicator is a contribution | **Does not survive.** It changes nothing, in two separate ways (below). |
| Zero returns measure non-trading | **Does not survive.** 88% of zero-return days had positive volume. |
| Adjusted matrix is a valid correlation matrix | **Survives.** PSD, min eigenvalue 0.389, no off-diagonal above 1. |
| Mean correlation +127% | **Number reproduces (+126.6%)**, and 94% of it comes from the lead-lag terms, not from renormalisation. Its interpretation is open (see Day Price note). |
| "Lifts the spectrum uniformly" | **Wrong.** Trace is fixed at 32; ranks 1 to 12 go up, ranks 13 to 32 go down. |
| 2 signal eigenvalues raw vs 5 adjusted | **Fragile.** With σ² = 1 − λ₁/N it is 4 vs 7, and the iterative σ² has no stable edge. |
| Five interpretable Dimson factors | **Only factor 1 is robust.** Factor 2 is marginal; factors 3 to 5 are not stable under bootstrap. |

## 1. Streak indicator

- In the code the streak is detected on **standardised** returns. After
  standardising, a zero log return becomes −mean/std, so `std_r == 0` is never
  true. The mask removes **0** observations, and the matrix with and without the
  mask is identical (difference 0.0).
- If streaks are detected on raw log returns, as the paper describes, 541 lag
  observations (1.37%) are masked, but every one of them is already exactly 0, so
  zeroing them changes nothing. Referee 1's point holds by construction.
- The only version that changes anything (streak on raw, mask on the
  standardised lag) moves correlations by at most 0.0005. That is a demeaning
  artefact.
- Streaks longer than 3 days exist: 214 in total, in 31 of 32 stocks. UCHM has
  29 (167 days, longest 15); UMME's longest is 47 days. So the problem is the
  definition, not a lack of streaks.

## 2. PSD and normalisation

- Min eigenvalue: raw 0.601, adjusted 0.389, unnormalised Dimson matrix 0.310.
  All positive definite.
- Normalisation divides by √(Dᵢᵢ Dⱼⱼ), with Dᵢᵢ = 1 + 2ρ₁ᵢ (lag-1
  autocorrelation). 23 of 32 diagonals are below 1 (negative autocorrelation,
  lowest SASN 0.57), none are ≤ 0. The highest are SCOM 1.52, KCB 1.48 and EQTY
  1.40, the most liquid stocks.
- Mean off-diagonal correlation: raw 0.0285, adjusted 0.0646 (+126.6%). Keeping
  the raw variances in the denominator gives 0.0623, so 93.7% of the increase
  comes from the lead-lag cross-covariances and 6.3% from the normalisation.
  Renormalisation actually lowers λ₁ (3.93 before, 3.52 after).

## 3. Marchenko–Pastur bounds

| | raw | adjusted |
|---|---|---|
| λ₁ | 2.231 | 3.523 |
| σ² = 1 (paper), λ₊ = 1.348 | 2 signals | 5 signals |
| σ² = 1 − λ₁/N, λ₊ = 1.254 / 1.199 | **4** | **7** |
| Iterative σ² | no fixed point (count runs to 32) | no fixed point |

The bulk has no clear edge: eigenvalues 2 to 12 decline smoothly, so the count
depends on the σ² choice. The adjusted matrix always has about 3 more, but the
"2 vs 5" framing does not hold.

## 4. Eigenvectors and the λ₃ / λ₄ gap

- Overlaps |u_raw,k · u_adj,k| for k = 1..5: 0.977, 0.764, 0.794, **0.139**,
  0.562. The random-vector level for N = 32 is about 0.14, so adjusted u4 has no
  counterpart among the raw top 5.
- λ₃ − λ₄ (adjusted) = 0.012, i.e. 0.8% of λ₄ and a third of the average bulk
  spacing (0.036). Raw gap is 0.033.
- Block bootstrap (500 reps, 20-day blocks): median overlap with the full-sample
  vector is u1 0.977, u2 0.758, u3 0.351, u4 0.361, u5 0.309. Only u1 has
  overlap > 0.8 in every rep. Factors 3 to 5 cannot be labelled separately.

## 5. Volume data

The panel has a `Volume` column. Missing volume is treated as no trade.

- 7,505 zero-return stock-days: 876 (11.7%) with no volume, 6,629 (88.3%) traded
  with an unchanged price.
- UCHM: 558 zero days, 547 of them (98%) traded. Its median price is KES 0.22,
  so one KES 0.01 tick is a 4.5% move. HAFR (price 0.36) is the same. Their zeros
  are mostly price discreteness, not non-trading.
- Real non-trading is concentrated in LBTY, SMER, UMME, SASN, NBV and FTGH.

## Something new worth checking: what "Day Price" is

Liquid stocks have **positive** lag-1 autocorrelation: SCOM 0.26, KCB 0.24,
EQTY 0.20, ABSA 0.15. Non-trading cannot do that. A positive autocorrelation near
0.25 is what you get when the price series is an intraday average (Working,
1960). If NSE's "Day Price" is a volume-weighted average rather than the last
trade, the averaging alone creates lag-1 autocorrelation and lead-lag
cross-correlation. Part of the Dimson increase would then be an averaging
artefact, not a thin-trading correction. This needs confirming against NSE's
price definition before the framework is redesigned.
