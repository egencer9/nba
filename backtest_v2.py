# Round 6: backtest of the user's v2 model.
#   Poss_g = average over both teams of (FGA - ORB + TOV + 0.44*FTA)
#   e_ig   = 100 * pts_i / Poss_g ;  w_g = 0.5^(days ago / T)
#   min sum w (e - mu - O_i + D_j - h*s - beta*b)^2 + lam * sum[(O-O0)^2 + (D-D0)^2]
#   PossHat = Pace_A + Pace_B - Pace_lg  (pace from past games only, same weights)
#   PTS_A = PossHat/100 * (mu + O_A - D_B + h*s_A + beta*b_A)
#   P(A) = Phi(m/sigma_m),  P(over L) = Phi((Total - L)/sigma_T)
# Walk-forward. Settings tuned on the first half of testable games, scored on the last half.
import csv, datetime as dt, itertools
from math import erf, sqrt, log
import numpy as np

G = list(csv.DictReader(open('box_games.csv')))
R0 = {r['team']: (float(r['ortg_adj']), float(r['drtg_adj'])) for r in csv.DictReader(open('ratings_2025_26.csv'))}
teams = sorted(R0); T_ = {t: i for i, t in enumerate(teams)}; n = len(teams); N = len(G)
day = np.array([(dt.date(2026, int(g['date'][:2]), int(g['date'][2:])) - dt.date(2026, 10, 20)).days for g in G])
ai = np.array([T_[g['away']] for g in G]); hi = np.array([T_[g['home']] for g in G])
ot = np.array([int(g['ot']) for g in G]); mins = 48 + 5 * ot
def poss_team(g, s): return int(g[s+'fga']) - int(g[s+'orb']) + int(g[s+'tov']) + 0.44 * int(g[s+'fta'])
POSS = np.array([(poss_team(g, 'a') + poss_team(g, 'h')) / 2 for g in G])
PACE = POSS * 48 / mins                                   # possessions per 48 minutes
PA = np.array([int(g['apts']) for g in G], float); PH = np.array([int(g['hpts']) for g in G], float)
EA = 100 * PA / POSS; EH = 100 * PH / POSS                 # efficiencies (OT cancels out)
A48 = PA * 48 / mins; H48 = PH * 48 / mins                  # targets: regulation-equivalent points
# back-to-back from true game dates
last = {}; b2b = np.zeros((N, 2))
for i in range(N):
    for k, t in enumerate((ai[i], hi[i])):
        b2b[i, k] = 1.0 if t in last and day[i] - last[t] == 1 else 0.0
    last[ai[i]] = last[hi[i]] = day[i]
# priors from last season (adjusted ratings, relative to that league's average)
o_prev = np.array([R0[t][0] for t in teams]); d_prev = np.array([R0[t][1] for t in teams])
O0_raw = o_prev - o_prev.mean(); D0_raw = d_prev.mean() - d_prev        # high D = good defence
LG_PACE0, LG_EFF0 = 99.0, 115.0                                         # weak starting values for the first days

cnt = np.zeros(n); test = []
for i in range(N):
    if min(cnt[ai[i]], cnt[hi[i]]) >= 5: test.append(i)
    cnt[ai[i]] += 1; cnt[hi[i]] += 1
tune, hold = test[:len(test) // 2], test[len(test) // 2:]

# design rows: 2 per game (away scoring, home scoring)
P = 3 + 2 * n   # mu, h, beta, O[30], D[30]
X = np.zeros((2 * N, P)); Y = np.zeros(2 * N); GI = np.repeat(np.arange(N), 2)
for i in range(N):
    for k, (o, d, s, e) in enumerate(((ai[i], hi[i], -1, EA[i]), (hi[i], ai[i], +1, EH[i]))):
        r = 2 * i + k; X[r, 0] = 1; X[r, 1] = s; X[r, 2] = b2b[i, k]; X[r, 3 + o] = 1; X[r, 3 + n + d] = -1; Y[r] = e

def fit(i, T, lam, shrink, use_h=True, use_b=True):
    m = GI < i; dnow = day[i] if i < N else day[-1] + 1
    w = 0.5 ** ((dnow - day[GI[m]]) / T) if T else np.ones(m.sum())
    th0 = np.zeros(P); th0[0] = LG_EFF0; th0[3:3 + n] = shrink * O0_raw; th0[3 + n:] = shrink * D0_raw
    pen = np.full(P, float(lam)); pen[0] = 1e-3; pen[1] = 1.0 if use_h else 1e9; pen[2] = 1.0 if use_b else 1e9
    th0[1] = th0[2] = 0.0
    Xm = X[m]; M = Xm.T @ (Xm * w[:, None]) + np.diag(pen)
    return np.linalg.solve(M, Xm.T @ (w * Y[m]) + pen * th0)

def pace_est(i, T, k0=3.0):
    """weighted pace per team from past games only; k0 games of league-average prior"""
    pr = np.arange(i); dnow = day[i] if i < N else day[-1] + 1
    w = 0.5 ** ((dnow - day[pr]) / T) if T else np.ones(i)
    lg = (np.sum(w * PACE[pr]) + k0 * LG_PACE0) / (np.sum(w) + k0)
    tp = np.zeros(n)
    for t in range(n):
        m = (ai[pr] == t) | (hi[pr] == t)
        tp[t] = (np.sum(w[m] * PACE[pr][m]) + k0 * lg) / (np.sum(w[m]) + k0)
    return tp, lg

def predict(i, T, lam, shrink, **kw):
    th = fit(i, T, lam, shrink, **kw); tp, lg = pace_est(i, T)
    ph = tp[ai[i]] + tp[hi[i]] - lg
    mu, h, be = th[0], th[1], th[2]; O = th[3:3 + n]; D = th[3 + n:]
    pa = ph / 100 * (mu + O[ai[i]] - D[hi[i]] - h + be * b2b[i, 0])
    phm = ph / 100 * (mu + O[hi[i]] - D[ai[i]] + h + be * b2b[i, 1])
    return pa, phm

# ---- previous best (round 5): season-snapshot pace x weighted raw efficiencies, +-0.65 home ----
SNAP = {r['team']: float(r['pace']) for r in csv.DictReader(open('team_pace.csv'))}
snap = np.array([(SNAP[G[i]['away']] + SNAP[G[i]['home']]) / 2 for i in range(N)])
def round5(i, T=30):
    pr = np.arange(i); w = 0.5 ** ((day[i] - day[pr]) / T)
    def eff(t, kind):
        ma = ai[pr] == t; mh = hi[pr] == t
        pts = np.where(ma, A48[pr] if kind == 'o' else H48[pr], 0) + np.where(mh, H48[pr] if kind == 'o' else A48[pr], 0)
        return 100 * np.sum(w * pts) / np.sum(w * (ma | mh) * snap[pr])
    pa = snap[i] * (eff(ai[i], 'o') + eff(hi[i], 'd')) / 200 - 0.65
    ph = snap[i] * (eff(hi[i], 'o') + eff(ai[i], 'd')) / 200 + 0.65
    return pa, ph

def round5_honest(i, T=30):
    pr = np.arange(i); w = 0.5 ** ((day[i] - day[pr]) / T)
    tp, lg = pace_est(i, T)
    def eff(t, kind):
        ma = ai[pr] == t; mh = hi[pr] == t
        pts = np.where(ma, PA[pr] if kind == 'o' else PH[pr], 0) + np.where(mh, PH[pr] if kind == 'o' else PA[pr], 0)
        return 100 * np.sum(w * pts) / np.sum(w * (ma | mh) * POSS[pr])
    poss = (tp[ai[i]] + tp[hi[i]]) / 2
    return poss * (eff(ai[i], 'o') + eff(hi[i], 'd')) / 200 - 0.65, poss * (eff(hi[i], 'o') + eff(ai[i], 'd')) / 200 + 0.65

def score(Pd, idx):
    idx = np.array(idx); pa = np.array([Pd[i][0] for i in idx]); ph = np.array([Pd[i][1] for i in idx])
    m = ph - pa; am = H48[idx] - A48[idx]; t = ph + pa; at = H48[idx] + A48[idx]
    e = np.concatenate([np.abs(pa - A48[idx]), np.abs(ph - H48[idx])])
    return dict(team=e.mean(), total=np.abs(t - at).mean(), margin=np.abs(m - am).mean(),
                win=np.mean((m > 0) == (am > 0)), rm=am - m, rt=at - t, m=m, am=am, err=e)

# ---- tune on first half ----
grid = list(itertools.product((15, 30, 60, None), (2, 5, 10, 20, 40), (0.0, 0.25, 0.5, 0.75)))
res = []
for T, lam, sh in grid:
    Pd = {i: predict(i, T, lam, sh) for i in tune}; res.append((score(Pd, tune)['team'], T, lam, sh))
res.sort(key=lambda r: r[0]); _, T, lam, sh = res[0]
print(f"{N} games; testable {len(test)}; tune {len(tune)}; holdout {len(hold)}")
print("top 5 settings on tune half:", [(round(r[0], 3), r[1], r[2], r[3]) for r in res[:5]])

best = {i: predict(i, T, lam, sh) for i in test}
r5 = {i: round5(i) for i in test}
lgm = {i: (np.mean(np.r_[A48[:i], H48[:i]]),) * 2 for i in test}
r5h = {i: round5_honest(i) for i in test}
abl = {
    'v2 without last-season priors': {i: predict(i, T, lam, 0.0) for i in hold},
    'v2 without home term': {i: predict(i, T, lam, sh, use_h=False) for i in hold},
    'v2 without back-to-back': {i: predict(i, T, lam, sh, use_b=False) for i in hold},
    'v2 without recency (T = inf)': {i: predict(i, None, lam, sh) for i in hold},
}
base = score(r5, hold)['err']
print(f"\nHoldout (last {len(hold)} games). 'vs R5' = change in team MAE vs round-5 formula, with 95% range")
print(f"{'model':40} {'team':>6} {'vs R5':>15} {'total':>6} {'margin':>7} {'winner':>6}")
for name, Pd in [('league mean', lgm), ('round-5 formula (previous best)', r5), ('round-5, no lookahead (box-score pace)', r5h), (f'v2 tuned (T={T}, lam={lam}, prior={sh})', best)] + list(abl.items()):
    s = score(Pd, hold); d = s['err'] - base; ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if d.any() else 0
    print(f"{name:40} {s['team']:6.2f} {d.mean():+7.2f} (±{ci:.2f}) {s['total']:6.2f} {s['margin']:7.2f} {s['win']:6.0%}")

# ---- probabilities: sigma from tune half, judged on holdout ----
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
st, sh_ = score(best, tune), score(best, hold)
sm = st['rm'].std(ddof=1); sT = st['rt'].std(ddof=1); biasT = st['rt'].mean()
print(f"\nsigma_m = {sm:.1f}, sigma_T = {sT:.1f} (from tune half); total bias on tune half {biasT:+.1f}")
for label, s in (('v2', sh_), ('round-5', score(r5, hold)), ('r5-honest', score(r5h, hold))):
    p = np.array([Phi(x / sm) for x in s['m']]); y = (s['am'] > 0).astype(float); pc = np.clip(p, 1e-4, 1 - 1e-4)
    print(f"  {label:8} holdout Brier {np.mean((p - y) ** 2):.4f} (coin 0.2500)  log-loss {-np.mean(y*np.log(pc)+(1-y)*np.log(1-pc)):.4f} (coin 0.6931)")
p = np.array([Phi(x / sm) for x in sh_['m']]); y = (sh_['am'] > 0)
for lo, hi_ in ((0, .35), (.35, .5), (.5, .65), (.65, 1.01)):
    b = (p >= lo) & (p < hi_)
    if b.sum(): print(f"  v2 said {lo:.2f}-{min(hi_,1):.2f}: n={b.sum():3d} avg {p[b].mean():.2f} actual {y[b].mean():.2f}")
z = sh_['rt'] / sT
print(f"  total: share of holdout totals inside model's 50% range {np.mean(np.abs(z) < 0.674):.0%}, 80% range {np.mean(np.abs(z) < 1.2816):.0%}")

# ---- fitted effects on all games ----
th = fit(N, T, lam, sh); tp, lg = pace_est(N, T)
print(f"\nFitted on all {N} games: mu {th[0]:.1f} pts/100, home h {th[1]:+.2f} pts/100 (each side), back-to-back beta {th[2]:+.2f} pts/100; league pace {lg:.1f}")
O = th[3:3+n]; D = th[3+n:]
order = np.argsort(-(O + D))
print("Top 5 net (O+D):", ", ".join(f"{teams[k]} {O[k]+D[k]:+.1f}" for k in order[:5]))
print("Bottom 5:", ", ".join(f"{teams[k]} {O[k]+D[k]:+.1f}" for k in order[-5:]))
