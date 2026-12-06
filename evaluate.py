#!/usr/bin/env python3
"""Walk-forward evaluation: availability adjustment and comparison with the betting market.

  python3 evaluate.py

Needs data/box_games.csv (pipeline.py), data/player_games.csv (players.py) and
data/market_lines.csv (closing lines, see market_lines.py notes in findings.md).

1. Availability: for each game, team ratings use only earlier games. The adjustment uses who actually
   played (perfect injury information, an upper bound on what a pre-game injury report gives).
   K is chosen on the first half of games and scored on the second half.
2. Market: model margin and total against ESPN closing spread and total, the same games.
   Reports MAE, a market + model blend, against-the-spread record when the model disagrees, and
   win-probability log-loss against the no-vig moneyline.
"""
import csv, datetime as dt, math, os
import pipeline as pl, players as pp

MIN_GAMES = 5


def load_games():
    rows = list(csv.DictReader(open(os.path.join(pl.DATA, "box_games.csv"))))
    for r in rows:
        for k in ("apts", "hpts", "ot", "afga", "aorb", "atov", "afta", "hfga", "horb", "htov", "hfta"): r[k] = int(r[k])
    return pl.prepare(rows)


def load_lines():
    path = os.path.join(pl.DATA, "market_lines.csv"); L = {}
    if not os.path.exists(path): return L
    for r in csv.DictReader(open(path)):
        def f(x):
            try: return float(x)
            except (TypeError, ValueError): return None
        L[(r["date"], r["away"], r["home"])] = dict(spread=f(r["home_spread"]), total=f(r["total"]),
                                                     aml=f(r["away_ml"]), hml=f(r["home_ml"]))
    return L


def ml_prob(a, h):
    """No-vig home win probability from American moneylines."""
    if a is None or h is None: return None
    imp = lambda o: 100 / (o + 100) if o > 0 else -o / (-o + 100)
    pa, ph = imp(a), imp(h); return ph / (pa + ph)


def records():
    G = load_games(); PG = pp.load_player_games(); prior = pp.prior_bpm()
    played = {}
    for r in PG: played.setdefault((r["date"], r["away"], r["home"], r["team"]), set()).add(r["pid"])
    cnt, out, cache = {}, [], {}
    for g in G:
        if min(cnt.get(g["away"], 0), cnt.get(g["home"], 0)) >= MIN_GAMES:
            d = g["date"]
            if d not in cache: cache[d] = (*pl.ratings(G, d), pp.player_table(PG, d, prior))
            R, lg, P = cache[d]
            p = pl.project(R, lg, g["away"], g["home"])
            k = pp.K; pp.K = 1.0
            da = pp.delta(P, pp.presence(PG, G, d, g["away"]), {x: 1.0 for x in played.get((d, g["away"], g["home"], g["away"]), ())})
            dh = pp.delta(P, pp.presence(PG, G, d, g["home"]), {x: 1.0 for x in played.get((d, g["away"], g["home"], g["home"]), ())})
            pp.K = k
            m = g["mins"] / 48
            out.append(dict(date=d, away=g["away"], home=g["home"], poss=p["poss"], pa=p["pa"], ph=p["ph"],
                            da=da, dh=dh, apts=g["apts"] / m, hpts=g["hpts"] / m, raw_margin=g["hpts"] - g["apts"],
                            raw_total=g["apts"] + g["hpts"]))
        for t in (g["away"], g["home"]): cnt[t] = cnt.get(t, 0) + 1
    return out


def adjusted(r, K):
    s = K * r["poss"] / 100
    pa = r["pa"] + s * (r["da"] - r["dh"]) / 2
    ph = r["ph"] + s * (r["dh"] - r["da"]) / 2
    return pa, ph


def score(recs, K):
    e = t = mg = w = ll = br = 0.0
    for r in recs:
        pa, ph = adjusted(r, K); m = ph - pa
        e += abs(pa - r["apts"]) + abs(ph - r["hpts"]); t += abs(pa + ph - r["apts"] - r["hpts"])
        mg += abs(m - (r["hpts"] - r["apts"])); w += (m > 0) == (r["hpts"] > r["apts"])
        q = min(max(pl.Phi(m / pl.SIGMA_M), 1e-6), 1 - 1e-6); y = r["hpts"] > r["apts"]
        ll -= math.log(q if y else 1 - q); br += (q - y) ** 2
    n = len(recs)
    return dict(team=e / 2 / n, total=t / n, margin=mg / n, winner=w / n, logloss=ll / n, brier=br / n)


def main():
    recs = records(); n = len(recs); half = n // 2
    tune, hold = recs[:half], recs[half:]
    print(f"Availability: {n} games (tune {len(tune)}, holdout {len(hold)})")
    grid = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    for K in grid:
        a, b = score(tune, K), score(hold, K)
        print(f"  K={K:4.2f}  tune margin MAE {a['margin']:.2f}  holdout: team {b['team']:.2f}  total {b['total']:.2f}  "
              f"margin {b['margin']:.2f}  winner {b['winner']:.0%}  log-loss {b['logloss']:.3f}  Brier {b['brier']:.4f}")
    K = min(grid, key=lambda k: score(tune, k)["margin"])
    print(f"  chosen K = {K} (best margin MAE on tune half)")

    L = load_lines(); M = []
    for r in recs:
        ln = L.get((r["date"].isoformat(), r["away"], r["home"]))
        if not ln or ln["spread"] is None or ln["total"] is None: continue
        for k_lbl, KK in (("base", 0.0), ("avail", K)):
            pa, ph = adjusted(r, KK); r[k_lbl + "_m"] = ph - pa; r[k_lbl + "_t"] = pa + ph
        r.update(mk_m=-ln["spread"], mk_t=ln["total"], mk_p=ml_prob(ln["aml"], ln["hml"])); M.append(r)
    if not M:
        print("\nNo market lines found in data/market_lines.csv."); return
    print(f"\nMarket comparison: {len(M)} games with closing lines (raw final score, overtime included)")
    mae = lambda xs: sum(abs(x) for x in xs) / len(xs)
    for lbl, km, kt in (("Market (closing)", "mk_m", "mk_t"), ("Model", "base_m", "base_t"), ("Model + availability", "avail_m", "avail_t")):
        print(f"  {lbl:22} margin MAE {mae([r[km] - r['raw_margin'] for r in M]):5.2f}   total MAE {mae([r[kt] - r['raw_total'] for r in M]):5.2f}")
    # how much of the model to mix into the market (least squares on the difference)
    for lbl, km, kt in (("model", "base_m", "base_t"), ("model+avail", "avail_m", "avail_t")):
        for what, k, mk, y in (("margin", km, "mk_m", "raw_margin"), ("total", kt, "mk_t", "raw_total")):
            num = sum((r[k] - r[mk]) * (r[y] - r[mk]) for r in M); den = sum((r[k] - r[mk]) ** 2 for r in M)
            wgt = num / den if den else 0
            # standard error of the weight
            res = [r[y] - r[mk] - wgt * (r[k] - r[mk]) for r in M]
            se = math.sqrt(sum(x * x for x in res) / (len(M) - 1) / den) if den else 0
            print(f"  best weight on {lbl:11} for {what:6}: {wgt:+.2f} ± {se:.2f}  (0 = model adds nothing to the market)")
    # betting record when the model disagrees with the line
    print("  Against the spread / totals (pushes skipped; break-even at -110 is 52.4%):")
    for lbl, km, kt in (("model", "base_m", "base_t"), ("model+avail", "avail_m", "avail_t")):
        for edge in (0, 3, 5):
            ws = ls = wt = lt = 0
            for r in M:
                e = r[km] - r["mk_m"]
                if abs(e) >= edge and e != 0 and r["raw_margin"] != r["mk_m"]:
                    if (e > 0) == (r["raw_margin"] > r["mk_m"]): ws += 1
                    else: ls += 1
                e = r[kt] - r["mk_t"]
                if abs(e) >= edge and e != 0 and r["raw_total"] != r["mk_t"]:
                    if (e > 0) == (r["raw_total"] > r["mk_t"]): wt += 1
                    else: lt += 1
            f = lambda w, l: f"{w}-{l} ({w / (w + l):.1%})" if w + l else "-"
            print(f"    {lbl:11} edge ≥ {edge}: spread {f(ws, ls):16} total {f(wt, lt)}")
    Q = [r for r in M if r["mk_p"] is not None]
    if Q:
        ll = lambda key: sum(-math.log(min(max(r[key] if r["raw_margin"] > 0 else 1 - r[key], 1e-6), 1)) for r in Q) / len(Q)
        for r in Q: r["pb"] = pl.Phi(r["base_m"] / pl.SIGMA_M); r["pv"] = pl.Phi(r["avail_m"] / pl.SIGMA_M)
        print(f"  Win probability log-loss ({len(Q)} games): market {ll('mk_p'):.3f}, model {ll('pb'):.3f}, model+avail {ll('pv'):.3f}")
        bs = lambda key, R=Q: sum((r[key] - (r["raw_margin"] > 0)) ** 2 for r in R) / len(R)
        print(f"  Brier score ({len(Q)} games): market {bs('mk_p'):.4f}, model {bs('pb'):.4f}, model+avail {bs('pv'):.4f}")
        H = Q[len(Q) // 2:]
        print(f"  Brier score, holdout ({len(H)} games): market {bs('mk_p', H):.4f}, model {bs('pb', H):.4f}, model+avail {bs('pv', H):.4f}")
        print(f"  Brier of always 50%: 0.2500")


if __name__ == "__main__":
    main()
