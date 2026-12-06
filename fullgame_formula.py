# Round 5: the goal.txt formula applied to the FULL game, then extra variables added one at a time.
#   projected pts(A) = (poss x A's off efficiency + poss x B's def efficiency) / 2
# Walk-forward: each game is predicted only from games before it.
# Settings are tuned on the first half of testable games and scored on the second half (holdout).
# Possessions use Basketball-Reference season pace (snapshot as of Dec 3, 2026). It includes the
# test games (a small lookahead), so a no-pace version is also reported to show what pace adds.
import csv, datetime as dt, itertools, statistics as st
import numpy as np

G = list(csv.DictReader(open('season_games_full.csv')))
PACE = {r['team']: float(r['pace']) for r in csv.DictReader(open('team_pace.csv'))}
teams = sorted(PACE); T = {t: i for i, t in enumerate(teams)}; n = len(teams)
N = len(G)
day = np.array([(dt.date(2026, int(g['slate'][:2]), int(g['slate'][2:])) - dt.date(2026, 10, 20)).days for g in G])
ot = np.array([g['nq'] != '4' for g in G])
scale = np.where(ot, 48 / 53, 1.0)                      # strip OT inflation, as in earlier rounds
A = np.array([int(g['atot']) for g in G]) * scale
H = np.array([int(g['htot']) for g in G]) * scale
ai = np.array([T[g['away']] for g in G]); hi = np.array([T[g['home']] for g in G])
cup = np.array([g['type'] == 'C' for g in G], float)
poss_pace = np.array([(PACE[g['away']] + PACE[g['home']]) / 2 for g in G])

# rest days from the true game date (URL slate date); first game counts as 3 days
last = {}; rest_a = np.zeros(N); rest_h = np.zeros(N)
for i, g in enumerate(G):
    for t, arr in ((g['away'], rest_a), (g['home'], rest_h)):
        arr[i] = min(day[i] - last[t], 4) if t in last else 3
    last[g['away']] = last[g['home']] = day[i]
b2b_a = (rest_a == 1).astype(float); b2b_h = (rest_h == 1).astype(float)

cnt = np.zeros(n); test = []
for i in range(N):
    if min(cnt[ai[i]], cnt[hi[i]]) >= 5: test.append(i)
    cnt[ai[i]] += 1; cnt[hi[i]] += 1
tune, hold = test[:len(test) // 2], test[len(test) // 2:]

# ---------- simple formula (no regression) ----------
def simple(i, poss, k, half):
    """k = shrinkage in games toward league efficiency; half = recency half-life in days (None = off)."""
    pr = np.arange(i)
    w = np.ones(i) if half is None else 0.5 ** ((day[i] - day[pr]) / half)
    lg = (np.sum(w * (A[pr] + H[pr]))) / (2 * np.sum(w * poss[pr]))
    def eff(t, kind):
        m_a = ai[pr] == t; m_h = hi[pr] == t
        pts = np.where(m_a, A[pr] if kind == 'off' else H[pr], 0) + np.where(m_h, H[pr] if kind == 'off' else A[pr], 0)
        m = (m_a | m_h)
        p = np.sum(w * m * poss[pr]); s = np.sum(w * pts)
        pbar = p / max(np.sum(w * m), 1e-9)
        return (s + k * lg * pbar) / (p + k * pbar)
    P = poss[i]
    pa = P * (eff(ai[i], 'off') + eff(hi[i], 'def')) / 2
    ph = P * (eff(hi[i], 'off') + eff(ai[i], 'def')) / 2
    return pa, ph

# ---------- regression version: efficiency = mu + team off + opp def + extras ----------
def build(poss, extras):
    cols = 1 + 2 * n + len(extras)
    X = np.zeros((2 * N, cols)); y = np.zeros(2 * N); gi = np.repeat(np.arange(N), 2); P = np.repeat(poss, 2)
    for i in range(N):
        for k, (o, d, pts, home, b_o, b_d, r_o, r_d) in enumerate((
                (ai[i], hi[i], A[i], 0, b2b_a[i], b2b_h[i], rest_a[i], rest_h[i]),
                (hi[i], ai[i], H[i], 1, b2b_h[i], b2b_a[i], rest_h[i], rest_a[i]))):
            r = 2 * i + k; X[r, 0] = 1; X[r, 1 + o] = 1; X[r, 1 + n + d] = 1
            feat = {'home': home, 'b2b': b_o, 'opp_b2b': b_d, 'rest': min(r_o, 3) - min(r_d, 3), 'cup': cup[i]}
            for c, e in enumerate(extras): X[r, 1 + 2 * n + c] = feat[e]
            y[r] = 100 * pts / poss[i]               # points per 100 possessions
    return X, y, gi, P

def reg(i, X, y, gi, P, lam, half):
    m = gi < i; w = np.ones(m.sum()) if half is None else 0.5 ** ((day[i] - day[gi[m]]) / half)
    pen = np.full(X.shape[1], float(lam)); pen[0] = 1e-6; pen[1 + 2 * n:] = 1.0   # extras lightly penalised
    Xm = X[m]; b = np.linalg.solve(Xm.T @ (Xm * w[:, None]) + np.diag(pen), Xm.T @ (w * y[m]))
    return tuple(X[2 * i + k] @ b * P[2 * i + k] / 100 for k in (0, 1))

def orig_points(i):
    pr = np.arange(i)
    def avg(t, kind):
        v = np.concatenate([(A if kind == 'f' else H)[pr][ai[pr] == t], (H if kind == 'f' else A)[pr][hi[pr] == t]])
        return v.mean()
    return (avg(ai[i], 'f') + avg(hi[i], 'a')) / 2, (avg(hi[i], 'f') + avg(ai[i], 'a')) / 2

def league(i):
    v = np.concatenate([A[:i], H[:i]]).mean(); return v, v

def metrics(P, idx):
    idx = np.array(idx); pa = np.array([P[i][0] for i in idx]); ph = np.array([P[i][1] for i in idx])
    e = np.concatenate([np.abs(pa - A[idx]), np.abs(ph - H[idx])])
    return dict(team=e.mean(), total=np.abs(pa + ph - A[idx] - H[idx]).mean(),
                margin=np.abs((ph - pa) - (H[idx] - A[idx])).mean(),
                win=np.mean(((ph - pa) > 0) == ((H[idx] - A[idx]) > 0)), err=e)

def tuned(fn, grid):
    best = min(grid, key=lambda c: metrics({i: fn(i, *c) for i in tune}, tune)['team'])
    return best, {i: fn(i, *best) for i in hold}

flat = np.full(N, np.mean(poss_pace))   # "no pace": same possessions for every game
halves = (None, 30, 60)
rows = []
def add(name, P, cfg=''):
    rows.append((name, metrics(P, hold), cfg))

add('League mean', {i: league(i) for i in hold})
add('Original formula, points only', {i: orig_points(i) for i in hold})
add('Formula as written (poss x eff)', {i: simple(i, poss_pace, 0, None) for i in hold})
c, P = tuned(lambda i, k: simple(i, poss_pace, k, None), [(k,) for k in (0, 2, 5, 10, 20)])
add(' + shrink to league avg', P, f'k={c[0]} games')
c, P = tuned(lambda i, k, h: simple(i, poss_pace, k, h), list(itertools.product((0, 2, 5, 10, 20), halves)))
add(' + recency weighting', P, f'k={c[0]}, half-life={c[1]} days')

lams = (1, 3, 10, 30); stepwise = [
    ('opp-adjusted ratings (regression)', []),
    (' + home court', ['home']),
    (' + back-to-back (self & opp)', ['home', 'b2b', 'opp_b2b']),
    (' + rest-day difference', ['home', 'b2b', 'opp_b2b', 'rest']),
    (' + Cup game', ['home', 'b2b', 'opp_b2b', 'rest', 'cup']),
]
fitted = {}
for name, ex in stepwise:
    X, y, gi, Pp = build(poss_pace, ex)
    c, P = tuned(lambda i, lam, h: reg(i, X, y, gi, Pp, lam, h), list(itertools.product(lams, halves)))
    add(name, P, f'lam={c[0]}, half-life={c[1]}'); fitted[name] = (ex, c)
# same best regression without pace, to show what pace contributes
X, y, gi, Pp = build(flat, ['home', 'b2b', 'opp_b2b'])
c, P = tuned(lambda i, lam, h: reg(i, X, y, gi, Pp, lam, h), list(itertools.product(lams, halves)))
add('home + b2b, WITHOUT pace', P, f'lam={c[0]}, half-life={c[1]}')

base = rows[1][1]['err']   # compare everything with the original points formula
print(f"{N} games, testable {len(test)}, tuned on first {len(tune)}, holdout = last {len(hold)} games\n")
print(f"{'Model (holdout)':38} {'team MAE':>8} {'vs orig (95%)':>16} {'total':>6} {'margin':>7} {'winner':>6}  settings")
for name, m, cfg in rows:
    d = m['err'] - base; ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if d.any() else 0
    print(f"{name:38} {m['team']:8.2f} {d.mean():+7.2f} (±{ci:.2f}) {m['total']:6.2f} {m['margin']:7.2f} {m['win']:6.0%}  {cfg}")

# coefficients of the full model on all games (for interpretation)
X, y, gi, Pp = build(poss_pace, ['home', 'b2b', 'opp_b2b', 'rest', 'cup'])
pen = np.full(X.shape[1], 10.0); pen[0] = 1e-6; pen[1 + 2 * n:] = 1.0
b = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ y)
avgp = poss_pace.mean() / 100
print(f"\nEffects on all {N} games (points per team per game, at average pace {poss_pace.mean():.1f}):")
for nm, v in zip(['home', 'own back-to-back', 'opp back-to-back', 'per extra rest day vs opp', 'Cup game'], b[1 + 2 * n:]):
    print(f"  {nm:28} {v * avgp:+.2f}")
print(f"  back-to-back rate: {np.mean(np.concatenate([b2b_a, b2b_h])):.0%} of team-games")

# ---------- extra variables added straight onto the best simple formula ----------
# Effect sizes are estimated walk-forward from earlier games only (regression on residuals of the
# team averages), then added to the formula's projection.
print("\nAdding variables directly to 'formula as written + recency' (k=0, half-life 30 days):")
best_simple = {i: simple(i, poss_pace, 0, 30) for i in test}
Xf, yf, gif, Pf = build(poss_pace, ['home', 'b2b', 'opp_b2b', 'rest', 'cup'])
names = ['home', 'b2b', 'opp_b2b', 'rest', 'cup']
def effects(i, use):
    # residual model: pts/100 = mu + teams(heavy shrink) + extras ; return extras' coefficients
    m = gif < i; Xm = Xf[m]; pen = np.full(Xf.shape[1], 10.0); pen[0] = 1e-6; pen[1 + 2 * n:] = 1.0
    keep = [0] + list(range(1, 1 + 2 * n)) + [1 + 2 * n + names.index(u) for u in use]
    Xk = Xm[:, keep]; b = np.linalg.solve(Xk.T @ Xk + np.diag(pen[keep]), Xk.T @ yf[m])
    return dict(zip(use, b[1 + 2 * n:]))
def with_extras(i, use, idx_set):
    pa, ph = best_simple[i]
    if not use: return pa, ph
    e = effects(i, use)
    out = []
    for k, p in ((0, pa), (1, ph)):
        r = 2 * i + k; adj = sum(e[u] * Xf[r, 1 + 2 * n + names.index(u)] for u in use)
        if 'home' in use: adj -= e['home'] / 2          # centre home effect: home +h/2, away -h/2
        out.append(p + adj * Pf[r] / 100)
    return tuple(out)
for label, use in (('formula + recency', []), (' + home', ['home']), (' + home + b2b', ['home', 'b2b', 'opp_b2b']),
                   (' + home + b2b + rest', ['home', 'b2b', 'opp_b2b', 'rest']),
                   (' + all (incl. Cup)', names)):
    P = {i: with_extras(i, use, hold) for i in hold}; m = metrics(P, hold)
    d = m['err'] - base; ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    Pt = {i: with_extras(i, use, tune) for i in tune}; mt = metrics(Pt, tune)
    print(f"  {label:26} tune {mt['team']:.2f} | holdout {m['team']:.2f} ({d.mean():+.2f} ±{ci:.2f} vs orig)  total {m['total']:.2f}  margin {m['margin']:.2f}  winner {m['win']:.0%}")
