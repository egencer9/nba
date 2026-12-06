# Round 7: tune the v2 model over the user's parameter ranges.
#   T 20-90 days, lambda 3-20, sigma_m 11-15, sigma_T 15-22; mu, h, beta, O, D come from the regression.
# T, lambda and prior weight: chosen by team MAE on the tune half.
# sigma_m: chosen by win log-loss on the tune half; sigma_T: by normal log-likelihood of game totals.
# Everything is then scored once on the holdout half.
import itertools
from math import erf, sqrt, log, pi
import numpy as np

src = open('backtest_v2.py').read().split('# ---- tune on first half ----')[0]
exec(src)   # data, fit(), pace_est(), predict(), round5_honest(), score(), tune/hold split

Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
def winll(m, am, s):
    p = np.clip(np.array([Phi(x / s) for x in m]), 1e-4, 1 - 1e-4); y = (am > 0)
    return -np.mean(np.where(y, np.log(p), np.log(1 - p))), np.mean((p - y) ** 2), p
def totnll(rt, s): return np.mean(0.5 * np.log(2 * pi * s * s) + rt ** 2 / (2 * s * s))

Ts, lams, priors = (20, 30, 45, 60, 90), (3, 5, 8, 12, 20), (0.0, 0.25, 0.5, 0.75)
SM = np.arange(11, 15.01, 0.5); ST = np.arange(15, 22.01, 0.5)
rows = []
for T, lam, sh in itertools.product(Ts, lams, priors):
    s = score({i: predict(i, T, lam, sh) for i in tune}, tune)
    rows.append((s['team'], T, lam, sh, s))
rows.sort(key=lambda r: r[0])
print(f"Grid: {len(rows)} settings (T x lambda x prior). Top 5 on tune half by team MAE:")
for r in rows[:5]: print(f"  MAE {r[0]:.3f}  T={r[1]}  lambda={r[2]}  prior={r[3]}")
# sensitivity: best MAE for each T and each lambda
print("  best tune MAE by T:", {T: round(min(r[0] for r in rows if r[1] == T), 3) for T in Ts})
print("  best tune MAE by lambda:", {l: round(min(r[0] for r in rows if r[2] == l), 3) for l in lams})

_, T, lam, sh, st = rows[0]
sm = min(SM, key=lambda s: winll(st['m'], st['am'], s)[0])
sT = min(ST, key=lambda s: totnll(st['rt'], s))
print(f"\nChosen: T={T}, lambda={lam}, prior={sh}, sigma_m={sm:.1f}, sigma_T={sT:.1f}")
print(f"  (unclipped best fits on tune half: residual sd margin {st['rm'].std(ddof=1):.1f}, total {st['rt'].std(ddof=1):.1f})")

# same treatment for the round-5 formula (box-score pace, no lookahead) so the comparison is fair
r5t = score({i: round5_honest(i) for i in tune}, tune)
sm5 = min(SM, key=lambda s: winll(r5t['m'], r5t['am'], s)[0]); sT5 = min(ST, key=lambda s: totnll(r5t['rt'], s))

hv2 = score({i: predict(i, T, lam, sh) for i in hold}, hold)
hr5 = score({i: round5_honest(i) for i in hold}, hold)
print(f"\nHoldout, last {len(hold)} games")
print(f"{'model':34} {'team':>6} {'total':>6} {'margin':>7} {'winner':>6} {'win log-loss':>12} {'Brier':>6} {'tot NLL':>7} {'80% tot':>7}")
for name, s, a, b in (('v2 tuned on your ranges', hv2, sm, sT), ('round 5 (box-score pace)', hr5, sm5, sT5)):
    ll, br, _ = winll(s['m'], s['am'], a)
    cov = np.mean(np.abs(s['rt'] / b) < 1.2816)
    print(f"{name:34} {s['team']:6.2f} {s['total']:6.2f} {s['margin']:7.2f} {s['win']:6.0%} {ll:12.4f} {br:6.4f} {totnll(s['rt'], b):7.3f} {cov:7.0%}")
print(f"{'coin flip / no information':34} {'':6} {'':6} {'':7} {'':6} {log(2):12.4f} {0.25:6.4f}")
print(f"  sigma used: v2 m={sm:.1f} T={sT:.1f} | round 5 m={sm5:.1f} T={sT5:.1f}")
d = hv2['err'] - hr5['err']; print(f"  v2 minus round 5, team MAE: {d.mean():+.2f} (95% range ±{1.96*d.std(ddof=1)/np.sqrt(len(d)):.2f})")

_, _, p = winll(hv2['m'], hv2['am'], sm); y = hv2['am'] > 0
print("\nv2 calibration on holdout (win probability):")
for lo, hi_ in ((0, .35), (.35, .5), (.5, .65), (.65, 1.01)):
    b = (p >= lo) & (p < hi_)
    if b.sum(): print(f"  said {lo:.2f}-{min(hi_,1):.2f}: n={b.sum():3d} avg {p[b].mean():.2f} actual {y[b].mean():.2f}")

th = fit(N, T, lam, sh); tp, lg = pace_est(N, T)
print(f"\nFinal fit on all {N} games: mu={th[0]:.1f}, h={th[1]:+.2f} per side, beta={th[2]:+.2f} (pts per 100 poss); league pace {lg:.1f}")
