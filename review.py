#!/usr/bin/env python3
"""Answers to the external review of report_v1_vs_v2 (round 9). All errors use raw final scores (overtime included).

  python3 review.py

A. K chosen by nested walk-forward (each game uses only K's record on earlier games).
B. Paired bootstrap v1 vs v2, all games and games where the availability adjustment is large.
C. Pre-game information (who played in the team's previous game) instead of who actually played.
D. Market comparison and betting records with z-scores, by half.
E. Totals: signed errors and bias.
F. sigma for the win probability, fitted walk-forward.
"""
import math, random
import pipeline as pl, evaluate as ev

GRID = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
WARMUP = 40          # games before nested K / sigma are fitted (K = 0, sigma = 14 until then)
B = 4000
random.seed(7)


def margin(r, K, info):
    pa, ph = ev.adjusted(r, K, info); return ph - pa


def nested_K(R, info):
    """For each game, the K with the lowest margin MAE over all games on earlier dates."""
    Ks = []
    for i, r in enumerate(R):
        past = [x for x in R[:i] if x["date"] < r["date"]]
        if len(past) < WARMUP: Ks.append(0.0); continue
        Ks.append(min(GRID, key=lambda K: sum(abs(margin(x, K, info) - x["raw_margin"]) for x in past)))
    return Ks


def nested_sigma(R, ms):
    out = []
    for i, r in enumerate(R):
        past = [j for j in range(i) if R[j]["date"] < r["date"]]
        if len(past) < WARMUP: out.append(14.0); continue
        out.append(math.sqrt(sum((ms[j] - R[j]["raw_margin"]) ** 2 for j in past) / len(past)))
    return out


def metrics(ms, R, sig=14.0):
    sig = sig if isinstance(sig, list) else [sig] * len(R)
    ae = [abs(m - r["raw_margin"]) for m, r in zip(ms, R)]
    p = [min(max(pl.Phi(m / s), 1e-6), 1 - 1e-6) for m, s in zip(ms, sig)]
    y = [r["raw_margin"] > 0 for r in R]
    br = [(q - t) ** 2 for q, t in zip(p, y)]
    ll = [-math.log(q if t else 1 - q) for q, t in zip(p, y)]
    win = [(m > 0) == t for m, t in zip(ms, y)]
    return dict(ae=ae, br=br, ll=ll, win=win)


def mean(x): return sum(x) / len(x) if x else float("nan")


def paired(a, b):
    """Mean of a - b with a paired bootstrap 95% interval."""
    d = [x - y for x, y in zip(a, b)]; n = len(d)
    bs = sorted(sum(d[random.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return mean(d), bs[int(0.025 * B)], bs[int(0.975 * B)]


def fmt(t, k=3): return f"{t[0]:+.{k}f} [{t[1]:+.{k}f}, {t[2]:+.{k}f}]"


def z_vs(w, l, p=0.5238):
    n = w + l; return (w / n - p) / math.sqrt(p * (1 - p) / n) if n else float("nan")


def ats(ms, R, L, edge=0.0):
    w = l = 0
    for m, r in zip(ms, R):
        line = -L[r["key"]]["spread"]; e = m - line
        if abs(e) < edge or e == 0 or r["raw_margin"] == line: continue
        if (e > 0) == (r["raw_margin"] > line): w += 1
        else: l += 1
    return w, l


def main():
    R = ev.records(); L = ev.load_lines()
    for r in R: r["key"] = (r["date"].isoformat(), r["away"], r["home"])
    n = len(R); half = n // 2; H = list(range(half, n)); F = list(range(half))
    sub = lambda xs, idx: [xs[i] for i in idx]
    print(f"{n} games; first half {F[0]}-{F[-1]} (to {R[half-1]['date']}), holdout from {R[half]['date']} ({len(H)} games)\n")

    # ---------------- A. nested K
    print("A. K chosen walk-forward (margin MAE on earlier games only)")
    V = {}
    V["v1"] = [margin(r, 0, "") for r in R]
    for info, lbl in (("", "perfect"), ("_pre", "pre-game"), ("_min", "pre-game, minutes")):
        Ks = nested_K(R, info)
        V["v2 fixed 0.5 " + lbl] = [margin(r, 0.5, info) for r in R]
        V["v2 nested " + lbl] = [margin(r, K, info) for r, K in zip(R, Ks)]
        hk = sub(Ks, H)
        print(f"  {lbl:18} K on holdout games: mean {mean(hk):.2f}, range {min(hk)}–{max(hk)}; last chosen {Ks[-1]}")
    print()

    # ---------------- B. paired bootstrap v1 vs v2
    M = {k: metrics(v, R) for k, v in V.items()}
    print("B. v1 vs v2, holdout, paired bootstrap (v2 minus v1; negative = v2 better). 95% intervals.")
    print(f"  {'version':30} {'margin MAE':>8}  {'Δ margin MAE':>24}  {'Δ Brier':>26}  {'Δ log-loss':>26}")
    for k in V:
        if k == "v1": continue
        a, b = M[k], M["v1"]
        print(f"  {k:30} {mean(sub(a['ae'], H)):8.2f}  {fmt(paired(sub(a['ae'], H), sub(b['ae'], H)), 2):>24}  "
              f"{fmt(paired(sub(a['br'], H), sub(b['br'], H)), 4):>26}  {fmt(paired(sub(a['ll'], H), sub(b['ll'], H)), 3):>26}")
    print(f"  {'v1':30} {mean(sub(M['v1']['ae'], H)):8.2f}")
    print("  Same on all games:")
    for k in ("v2 fixed 0.5 perfect", "v2 nested perfect", "v2 nested pre-game", "v2 fixed 0.5 pre-game"):
        print(f"    {k:28} Δ margin MAE {fmt(paired(M[k]['ae'], M['v1']['ae']), 2)}  Δ Brier {fmt(paired(M[k]['br'], M['v1']['br']), 4)}")
    print("  Games where the adjustment is large: |Δ_home − Δ_away| ≥ threshold (points per 100 possessions, K = 1):")
    for info, lbl in (("", "perfect"), ("_pre", "pre-game")):
        for th in (3, 5):
            idx = [i for i, r in enumerate(R) if abs(r["dh" + info] - r["da" + info]) >= th]
            k = "v2 fixed 0.5 " + lbl
            d = paired(sub(M[k]["ae"], idx), sub(M["v1"]["ae"], idx)); db = paired(sub(M[k]["br"], idx), sub(M["v1"]["br"], idx))
            wv1 = sum(sub(M["v1"]["win"], idx)); wv2 = sum(sub(M[k]["win"], idx))
            print(f"    {lbl:9} ≥{th}: {len(idx):3} games  v1 MAE {mean(sub(M['v1']['ae'], idx)):5.2f}  v2 {mean(sub(M[k]['ae'], idx)):5.2f}  "
                  f"Δ {fmt(d, 2)}  Δ Brier {fmt(db, 4)}  winners v1 {wv1} v2 {wv2}")
    print()

    # ---------------- C/D. market
    mk = [-L[r["key"]]["spread"] for r in R]
    mp = [ev.ml_prob(L[r["key"]]["aml"], L[r["key"]]["hml"]) for r in R]
    mkm = metrics(mk, R); y = [r["raw_margin"] > 0 for r in R]
    mkm["br"] = [(q - t) ** 2 for q, t in zip(mp, y)]; mkm["ll"] = [-math.log(q if t else 1 - q) for q, t in zip(mp, y)]
    print("C/D. Against the closing line (market probability = moneyline, vig removed proportionally)")
    for part, idx in (("first half", F), ("holdout", H), ("all", list(range(n)))):
        print(f"  {part} ({len(idx)} games): market MAE {mean(sub(mkm['ae'], idx)):.2f}, Brier {mean(sub(mkm['br'], idx)):.4f}")
        for k in ("v1", "v2 nested perfect", "v2 nested pre-game", "v2 fixed 0.5 pre-game"):
            a = M[k]
            dm = paired(sub(a["ae"], idx), sub(mkm["ae"], idx)); db = paired(sub(a["br"], idx), sub(mkm["br"], idx))
            w, l = ats(sub(V[k], idx), sub(R, idx), L); w3, l3 = ats(sub(V[k], idx), sub(R, idx), L, 3)
            print(f"    {k:22} MAE {mean(sub(a['ae'], idx)):.2f} (vs market {fmt(dm, 2)})  Brier {mean(sub(a['br'], idx)):.4f} "
                  f"(vs market {fmt(db, 4)})  ATS {w}-{l} {w/(w+l):.1%} z={z_vs(w, l):+.1f}; edge≥3 {w3}-{l3} z={z_vs(w3, l3):+.1f}")
    print()

    # ---------------- E. totals
    print("E. Totals (signed means, points)")
    for part, idx in (("first half", F), ("holdout", H), ("all", list(range(n)))):
        rr = sub(R, idx)
        mt = [r["pa"] + r["ph"] for r in rr]; lt = [L[r["key"]]["total"] for r in rr]; at = [r["raw_total"] for r in rr]
        d = [m - l for m, l in zip(mt, lt)]; e = [a - l for a, l in zip(at, lt)]
        c = sum((x - mean(d)) * (z - mean(e)) for x, z in zip(d, e)) / math.sqrt(sum((x - mean(d)) ** 2 for x in d) * sum((z - mean(e)) ** 2 for z in e))
        o = sum(1 for x, z in zip(d, e) if x != 0 and z != 0 and (x > 0) == (z > 0)); u = sum(1 for x, z in zip(d, e) if x != 0 and z != 0 and (x > 0) != (z > 0))
        print(f"  {part:10} model−line {mean(d):+5.2f}  actual−line {mean(e):+5.2f}  model−actual {mean([m - a for m, a in zip(mt, at)]):+5.2f}  "
              f"model says over {sum(x > 0 for x in d)}/{len(d)}  corr(model−line, actual−line) {c:+.2f}  O/U record {o}-{u}")
    print()

    # ---------------- F. sigma
    print("F. sigma of the margin (walk-forward RMS of earlier residuals) vs fixed 14")
    for k in ("v1", "v2 nested pre-game"):
        sig = nested_sigma(R, V[k])
        a, b = metrics(V[k], R, 14.0), metrics(V[k], R, sig)
        print(f"  {k:20} holdout sigma mean {mean(sub(sig, H)):.1f}  Brier fixed 14 {mean(sub(a['br'], H)):.4f} → fitted {mean(sub(b['br'], H)):.4f}  "
              f"Δ {fmt(paired(sub(b['br'], H), sub(a['br'], H)), 4)}")
    res_m = [m - r["raw_margin"] for m, r in zip(mk, R)]
    print(f"  residual SD around the market line: {math.sqrt(mean([x * x for x in res_m])):.1f}")


if __name__ == "__main__":
    main()
