#!/usr/bin/env python3
"""NBA upcoming-game pipeline: fetch data, build features, project scores and fair odds.

Steps
  1. Fetch each team's game log (box scores) and the monthly schedule from Basketball-Reference.
     Pages are cached in data/cache/ and requests are spaced out (the site allows about 20 a minute).
  2. Merge the logs into data/box_games.csv (one row per played game, checked from both teams' logs).
  3. Find unplayed games in the chosen window.
  4. Apply the model in model.tex, using only games played before each game:
       Pace_lg, Pace_X  (weighted, 30-day half-life, 3-game league prior)
       PossHat = Pace_A + Pace_B - Pace_lg
       PTS_A   = PossHat * (Off_A + Def_B) / 200 +/- 0.65
       P(win)  = Phi(margin / 14);  P(over L) = Phi((total - L) / 18);  odds = 1 / P
  5. Optional market lines from lines.csv (date,away,home,home_spread,total) add spread and total odds.
  6. Write data/predictions_<date>.csv and data/predictions_<date>.html, and print a table.

Usage
  python3 pipeline.py                 # games in the next 3 days
  python3 pipeline.py --days 7        # wider window
  python3 pipeline.py --refresh       # ignore the cache and download everything again
  python3 pipeline.py --backtest      # walk-forward check of the model on the fetched data
"""
import argparse, csv, datetime as dt, html, math, os, re, sys, time, urllib.request

SEASON = 2027                     # Basketball-Reference names a season by the year it ends
SEASON_START = dt.date(2026, 10, 1)
HALF_LIFE = 30.0                  # days
PRIOR_GAMES = 3.0                 # league-average pace prior, in games
PRIOR_PACE = 99.0
HOME = 0.65                       # points, +home / -away
SIGMA_M, SIGMA_T = 14.0, 18.0
DELAY = 3.5                       # seconds between requests
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data"); CACHE = os.path.join(DATA, "cache")

TEAMS = {  # abbreviation: (full name on the schedule, short name used in this project)
    "ATL": ("Atlanta Hawks", "Hawks"), "BOS": ("Boston Celtics", "Celtics"), "BRK": ("Brooklyn Nets", "Nets"),
    "CHO": ("Charlotte Hornets", "Hornets"), "CHI": ("Chicago Bulls", "Bulls"), "CLE": ("Cleveland Cavaliers", "Cavaliers"),
    "DAL": ("Dallas Mavericks", "Mavericks"), "DEN": ("Denver Nuggets", "Nuggets"), "DET": ("Detroit Pistons", "Pistons"),
    "GSW": ("Golden State Warriors", "Warriors"), "HOU": ("Houston Rockets", "Rockets"), "IND": ("Indiana Pacers", "Pacers"),
    "LAC": ("Los Angeles Clippers", "Clippers"), "LAL": ("Los Angeles Lakers", "Lakers"), "MEM": ("Memphis Grizzlies", "Grizzlies"),
    "MIA": ("Miami Heat", "Heat"), "MIL": ("Milwaukee Bucks", "Bucks"), "MIN": ("Minnesota Timberwolves", "Timberwolves"),
    "NOP": ("New Orleans Pelicans", "Pelicans"), "NYK": ("New York Knicks", "Knicks"), "OKC": ("Oklahoma City Thunder", "Thunder"),
    "ORL": ("Orlando Magic", "Magic"), "PHI": ("Philadelphia 76ers", "76ers"), "PHO": ("Phoenix Suns", "Suns"),
    "POR": ("Portland Trail Blazers", "Trail Blazers"), "SAC": ("Sacramento Kings", "Kings"), "SAS": ("San Antonio Spurs", "Spurs"),
    "TOR": ("Toronto Raptors", "Raptors"), "UTA": ("Utah Jazz", "Jazz"), "WAS": ("Washington Wizards", "Wizards"),
}
FULL2SHORT = {v[0]: v[1] for v in TEAMS.values()}
MONTHS = ["october", "november", "december", "january", "february", "march", "april"]

# ---------------------------------------------------------------- fetching
_last = [0.0]
def fetch(url, name, max_age_h, refresh):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not refresh and os.path.exists(path) and time.time() - os.path.getmtime(path) < max_age_h * 3600:
        return open(path, encoding="utf-8").read()
    wait = DELAY - (time.time() - _last[0])
    if wait > 0: time.sleep(wait)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                text = r.read().decode("utf-8", "replace")
            _last[0] = time.time()
            open(path, "w", encoding="utf-8").write(text)
            return text
        except Exception as e:
            _last[0] = time.time()
            if getattr(e, "code", None) == 404: return ""
            if attempt == 2:
                if os.path.exists(path):
                    print(f"  ! {name}: {e}; using older cached copy", file=sys.stderr)
                    return open(path, encoding="utf-8").read()
                raise
            time.sleep(10 * (attempt + 1))

def table_rows(page, table_id):
    i = page.find(f'id="{table_id}"')
    if i < 0: return []
    tb = page[i:page.find("</table>", i)]
    out = []
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S):
        cells = {k: html.unescape(re.sub(r"<[^>]+>", "", v)).strip()
                 for k, v in re.findall(r'data-stat="([^"]+)"[^>]*>(.*?)</t[hd]>', r, re.S)}
        if cells: out.append(cells)
    return out

def n_ot(s):
    s = (s or "").strip()
    return 0 if not s else (1 if s == "OT" else int(s[0]))

# ---------------------------------------------------------------- data
def build_games(max_age_h, refresh):
    """Merge all 30 team logs into one row per game; both teams' logs must agree."""
    games = {}
    for k, ab in enumerate(TEAMS, 1):
        page = fetch(f"https://www.basketball-reference.com/teams/{ab}/{SEASON}/gamelog/", f"log_{ab}.html", max_age_h, refresh)
        n = 0
        for c in table_rows(page, "team_game_log_reg"):
            if not re.match(r"\d", c.get("fga", "")) or not c.get("date", "")[:4].isdigit(): continue
            d = c["date"]; opp = c["opp_name_abbr"]; away_side = c.get("game_location") == "@"
            home, away = (opp, ab) if away_side else (ab, opp)
            g = games.setdefault((d, away, home), {"date": d, "away": TEAMS[away][1], "home": TEAMS[home][1], "ot": n_ot(c.get("overtimes"))})
            side = "a" if away_side else "h"; oside = "h" if away_side else "a"
            for stat in ("fga", "orb", "tov", "fta"):
                g[side + stat] = int(c[stat]); g[oside + stat + "_check"] = int(c["opp_" + stat])
            g[side + "pts"] = int(c["team_game_score"]); g[oside + "pts_check"] = int(c["opp_team_game_score"])
            n += 1
        print(f"  [{k:2}/30] {ab}: {n} games")
    rows, problems = [], []
    for key, g in sorted(games.items()):
        if "apts" not in g or "hpts" not in g:
            problems.append(f"{key}: only one team's log has it"); continue
        if any(g.get(s + "_check") not in (None, g[s]) for s in ("apts", "hpts", "afga", "hfga", "aorb", "horb", "atov", "htov", "afta", "hfta")):
            problems.append(f"{key}: the two logs disagree"); continue
        rows.append(g)
    if problems: print("  ! skipped:", *problems[:5], file=sys.stderr)
    return rows

def build_schedule(max_age_h, refresh, today):
    """All games of the season so far and ahead (months up to the current one + next)."""
    sched = []
    last_month = min(len(MONTHS), MONTHS.index(today.strftime("%B").lower()) + 2) if today.strftime("%B").lower() in MONTHS else len(MONTHS)
    for m in MONTHS[:last_month]:
        age = max_age_h if m == today.strftime("%B").lower() or m == MONTHS[min(last_month - 1, len(MONTHS) - 1)] else 24 * 30
        page = fetch(f"https://www.basketball-reference.com/leagues/NBA_{SEASON}_games-{m}.html", f"sched_{m}.html", age, refresh)
        for c in table_rows(page, "schedule"):
            try: d = dt.datetime.strptime(c.get("date_game", ""), "%a, %b %d, %Y").date()
            except ValueError: continue
            sched.append(dict(date=d, away=FULL2SHORT.get(c["visitor_team_name"], c["visitor_team_name"]),
                              home=FULL2SHORT.get(c["home_team_name"], c["home_team_name"]),
                              played=bool(c.get("home_pts")), time=c.get("game_start_time", ""),
                              cup="Cup" in c.get("game_remarks", "")))
    return sched

def save_games(rows, sched):
    cup = {(s["date"].isoformat(), s["away"], s["home"]) for s in sched if s["cup"]}
    path = os.path.join(DATA, "box_games.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "away", "home", "apts", "hpts", "ot", "afga", "aorb", "atov", "afta", "hfga", "horb", "htov", "hfta", "cup"])
        for g in rows:
            w.writerow([g["date"], g["away"], g["home"], g["apts"], g["hpts"], g["ot"], g["afga"], g["aorb"], g["atov"], g["afta"],
                        g["hfga"], g["horb"], g["htov"], g["hfta"], "C" if (g["date"], g["away"], g["home"]) in cup else "N"])
    return path

# ---------------------------------------------------------------- model (see model.tex)
def prepare(rows):
    G = []
    for g in rows:
        pa = lambda s: g[s + "fga"] - g[s + "orb"] + g[s + "tov"] + 0.44 * g[s + "fta"]
        poss = (pa("a") + pa("h")) / 2
        G.append(dict(date=dt.date.fromisoformat(g["date"]), away=g["away"], home=g["home"],
                      apts=g["apts"], hpts=g["hpts"], poss=poss, pace=poss * 48 / (48 + 5 * g["ot"]), mins=48 + 5 * g["ot"]))
    return G

def ratings(G, on):
    """Pace and efficiencies from games strictly before `on`."""
    past = [g for g in G if g["date"] < on]
    lg_w = lg_p = 0.0; acc = {}
    for g in past:
        w = 0.5 ** ((on - g["date"]).days / HALF_LIFE)
        lg_w += w; lg_p += w * g["pace"]
        for t, pf, pa_ in ((g["away"], g["apts"], g["hpts"]), (g["home"], g["hpts"], g["apts"])):
            a = acc.setdefault(t, [0.0, 0.0, 0.0, 0.0, 0.0])   # sum w, sum w*pace, sum w*pts for, sum w*pts against, sum w*poss
            a[0] += w; a[1] += w * g["pace"]; a[2] += w * pf; a[3] += w * pa_; a[4] += w * g["poss"]
    pace_lg = (lg_p + PRIOR_GAMES * PRIOR_PACE) / (lg_w + PRIOR_GAMES)
    R = {}
    for t, a in acc.items():
        R[t] = dict(pace=(a[1] + PRIOR_GAMES * pace_lg) / (a[0] + PRIOR_GAMES),
                    off=100 * a[2] / a[4], deff=100 * a[3] / a[4], games=sum(1 for g in past if t in (g["away"], g["home"])))
    return R, pace_lg

Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))

def project(R, pace_lg, away, home):
    A, H = R[away], R[home]
    poss = A["pace"] + H["pace"] - pace_lg
    pa = poss * (A["off"] + H["deff"]) / 200 - HOME
    ph = poss * (H["off"] + A["deff"]) / 200 + HOME
    m = ph - pa
    return dict(poss=poss, pa=pa, ph=ph, margin=m, total=pa + ph, p_home=Phi(m / SIGMA_M))

# ---------------------------------------------------------------- lines (optional)
def load_lines():
    path = os.path.join(HERE, "lines.csv"); L = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            try: L[(r["date"], r["away"], r["home"])] = (float(r["home_spread"]) if r.get("home_spread") else None,
                                                         float(r["total"]) if r.get("total") else None)
            except (KeyError, ValueError): pass
    return L

# ---------------------------------------------------------------- output
def write_outputs(preds, stamp):
    csv_path = os.path.join(DATA, f"predictions_{stamp}.csv")
    cols = ["date", "time_et", "away", "home", "cup", "poss", "away_pts", "home_pts", "home_margin", "total",
            "p_home", "odds_home", "odds_away", "home_spread", "p_home_cover", "odds_home_cover", "odds_away_cover",
            "total_line", "p_over", "odds_over", "odds_under", "games_away", "games_home",
            "adj_away", "adj_home", "out_away", "out_home"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for p in preds: w.writerow({k: p.get(k, "") for k in cols})
    esc = html.escape
    def cell(v, fmt="{:.2f}"): return "" if v in ("", None) else fmt.format(v)
    rows = "".join(
        f"<tr><td>{esc(p['date'])} {esc(p['time_et'])}</td><td>{esc(p['away'])} @ {esc(p['home'])}{' <b>Cup</b>' if p['cup'] else ''}</td>"
        f"<td>{p['away_pts']:.1f}–{p['home_pts']:.1f}</td><td>{p['total']:.1f}</td>"
        f"<td>{p['p_home']:.1%}</td><td>{p['odds_home']:.2f}</td><td>{p['odds_away']:.2f}</td>"
        f"<td>{cell(p.get('home_spread'), '{:+.1f}')}</td><td>{cell(p.get('odds_home_cover'))}</td><td>{cell(p.get('odds_away_cover'))}</td>"
        f"<td>{cell(p.get('total_line'), '{:.1f}')}</td><td>{cell(p.get('odds_over'))}</td><td>{cell(p.get('odds_under'))}</td>"
        f"<td class=miss>{esc(p['out_away']) or '–'} | {esc(p['out_home']) or '–'}<br><small>adj {p['adj_away']:+.1f} / {p['adj_home']:+.1f}</small></td></tr>"
        for p in preds)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NBA projections {stamp}</title><style>
:root{{color-scheme:light dark;--bg:light-dark(#fff,#14110e);--ink:light-dark(#1b1714,#f2ece4);--line:light-dark(#e6ded4,#2f2822);--mute:light-dark(#6b6159,#a89d92)}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;padding:24px max(4vw,16px)}}
h1{{font-size:28px;margin:0 0 4px}}p{{color:var(--mute);margin:0 0 16px;max-width:75ch}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%}}th,td{{padding:7px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}
th{{font-size:13px;color:var(--mute)}}td:nth-child(-n+2),th:nth-child(-n+2),.miss{{text-align:left}}.miss{{white-space:normal;min-width:16ch;font-size:13px}}
</style></head><body><h1>NBA projections</h1>
<p>Made {stamp} from Basketball-Reference box scores. Model: expected possessions (Pace A + Pace B − league pace) × average of offensive and opponent's defensive efficiency, 30-day recency weighting, ±0.65 home. Fair odds = 1 / probability, with σ margin 14 and σ total 18. Spread and total odds appear only for games listed in lines.csv. Times are US Eastern. Injuries, rest and trades: each team is adjusted for who is missing (Basketball-Reference injury list plus availability.csv) against who played in the games its ratings come from; adj = points per 100 possessions.</p>
<div class="scroll"><table><thead><tr><th>Date</th><th>Game</th><th>Score</th><th>Total</th><th>P(home)</th><th>Home</th><th>Away</th>
<th>Home spread</th><th>Home cover</th><th>Away cover</th><th>Line</th><th>Over</th><th>Under</th><th>Missing (away | home)</th></tr></thead><tbody>{rows}</tbody></table></div></body></html>"""
    html_path = os.path.join(DATA, f"predictions_{stamp}.html")
    open(html_path, "w", encoding="utf-8").write(page)
    return csv_path, html_path

# ---------------------------------------------------------------- backtest
def backtest(G):
    """Walk-forward check: games where both teams have 5+ earlier games."""
    cnt, errs, tot, wins, n = {}, [], [], 0, 0
    for g in G:
        if min(cnt.get(g["away"], 0), cnt.get(g["home"], 0)) >= 5:
            R, lg = ratings(G, g["date"]); p = project(R, lg, g["away"], g["home"])
            a48, h48 = g["apts"] * 48 / g["mins"], g["hpts"] * 48 / g["mins"]
            errs += [abs(p["pa"] - a48), abs(p["ph"] - h48)]; tot.append(abs(p["total"] - a48 - h48))
            wins += (p["margin"] > 0) == (h48 > a48); n += 1
        for t in (g["away"], g["home"]): cnt[t] = cnt.get(t, 0) + 1
    print(f"Backtest on {n} games: error per team {sum(errs)/len(errs):.2f} pts, on total {sum(tot)/len(tot):.2f}, winner right {wins/n:.0%}")

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=3, help="days ahead to project (default 3)")
    ap.add_argument("--refresh", action="store_true", help="download everything again, ignoring the cache")
    ap.add_argument("--max-age", type=float, default=6, help="hours before a cached page is downloaded again (default 6)")
    ap.add_argument("--backtest", action="store_true", help="also run a walk-forward check on the fetched data")
    ap.add_argument("--today", help="pretend today is this US date (YYYY-MM-DD)")
    args = ap.parse_args()
    today = dt.date.fromisoformat(args.today) if args.today else (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)).date()

    print("1/4 Fetching team game logs")
    rows = build_games(args.max_age, args.refresh)
    print("2/4 Fetching schedule")
    sched = build_schedule(args.max_age, args.refresh, today)
    path = save_games(rows, sched)
    G = prepare(rows)
    print(f"    {len(G)} played games saved to {os.path.relpath(path, HERE)}; latest {max(g['date'] for g in G)}")
    if args.backtest: backtest(G)

    print("    Fetching box scores and injury list")
    import players as pp
    pp.build_player_games(today, args.refresh); PG = pp.load_player_games()
    prior = pp.prior_bpm(refresh=args.refresh); inj = pp.injuries(args.max_age, args.refresh); manual = pp.manual_overrides()

    print("3/4 Projecting")
    lines = load_lines(); preds = []
    upcoming = [s for s in sched if not s["played"] and today <= s["date"] <= today + dt.timedelta(days=args.days)]
    cache = {}
    for s in upcoming:
        if s["date"] not in cache: cache[s["date"]] = (*ratings(G, s["date"]), pp.player_table(PG, s["date"], prior))
        R, lg, P = cache[s["date"]]
        if s["away"] not in R or s["home"] not in R: continue
        p = project(R, lg, s["away"], s["home"])
        # availability: injuries, rest and roster changes against the players the ratings were built on
        av_a, out_a = pp.expected_availability(P, s["away"], s["date"], inj, manual)
        av_h, out_h = pp.expected_availability(P, s["home"], s["date"], inj, manual)
        da = pp.delta(P, pp.presence(PG, G, s["date"], s["away"]), av_a)
        dh = pp.delta(P, pp.presence(PG, G, s["date"], s["home"]), av_h)
        sc = p["poss"] / 100
        p["pa"] += sc * (da - dh) / 2; p["ph"] += sc * (dh - da) / 2
        p["margin"] = p["ph"] - p["pa"]; p["total"] = p["pa"] + p["ph"]; p["p_home"] = Phi(p["margin"] / SIGMA_M)
        out = dict(date=s["date"].isoformat(), time_et=s["time"], away=s["away"], home=s["home"], cup=s["cup"],
                   poss=round(p["poss"], 1), away_pts=round(p["pa"], 1), home_pts=round(p["ph"], 1),
                   home_margin=round(p["margin"], 2), total=round(p["total"], 1), p_home=round(p["p_home"], 4),
                   odds_home=round(1 / p["p_home"], 2), odds_away=round(1 / (1 - p["p_home"]), 2),
                   games_away=R[s["away"]]["games"], games_home=R[s["home"]]["games"],
                   adj_away=round(da, 2), adj_home=round(dh, 2), out_away="; ".join(out_a), out_home="; ".join(out_h))
        sp, tl = lines.get((out["date"], s["away"], s["home"]), (None, None))
        if sp is not None:
            pc = Phi((p["margin"] + sp) / SIGMA_M)
            out.update(home_spread=sp, p_home_cover=round(pc, 4), odds_home_cover=round(1 / pc, 2), odds_away_cover=round(1 / (1 - pc), 2))
        if tl is not None:
            po = Phi((p["total"] - tl) / SIGMA_T)
            out.update(total_line=tl, p_over=round(po, 4), odds_over=round(1 / po, 2), odds_under=round(1 / (1 - po), 2))
        preds.append(out)

    print("4/4 Writing outputs")
    if not preds:
        print(f"    No unplayed games between {today} and {today + dt.timedelta(days=args.days)}. Try --days 10."); return
    c, h = write_outputs(preds, today.isoformat())
    print(f"\n{'Date':10} {'Game':30} {'Score':>13} {'Total':>6} {'P(home)':>8} {'Home':>5} {'Away':>5}")
    for p in preds:
        print(f"{p['date']:10} {p['away'] + ' @ ' + p['home']:30} {p['away_pts']:6.1f}-{p['home_pts']:<6.1f} {p['total']:6.1f} "
              f"{p['p_home']:8.1%} {p['odds_home']:5.2f} {p['odds_away']:5.2f}{'  Cup' if p['cup'] else ''}")
    print(f"\nSaved {os.path.relpath(c, HERE)} and {os.path.relpath(h, HERE)}")

if __name__ == "__main__":
    main()
