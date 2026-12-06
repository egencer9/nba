#!/usr/bin/env python3
"""Player availability: who played each game, how good they are, and who is out today.

Used by pipeline.py to adjust team ratings for injuries, rest and roster changes.

Data (all Basketball-Reference, cached in data/cache/):
  box/<id>.html        every played game's box score (fetched once, never changes)
  adv_2026.html        last season's advanced stats (BPM prior)
  injuries.html        current injury list (refreshed with --max-age)
Output: data/player_games.csv  (one row per player per game, minutes and per-game BPM)

The idea (see model.tex, section "Availability"):
  value_i  = (BPM_i - REPL) * MPG_i / 48        points per 100 possessions a player adds over a replacement
  Team ratings come from recent games, so they already reflect whoever played in them.
  For a game, Delta = sum_i value_i * (available_i - presence_i)
  where presence_i is the recency-weighted share of the team's recent games player i played.
  Delta is added to the team's margin (split half to its offence, half to its defence), scaled by K.
"""
import csv, datetime as dt, html, os, re, sys
import pipeline as pl

REPL = -2.0           # replacement-level BPM
PRIOR_MIN = 400.0     # minutes of weight on last season's BPM (or REPL for players without one)
K = 0.5               # scale on the availability adjustment (evaluate.py: tune half best 0.25, holdout best 0.75-1.0)
STATUS_AVAIL = {"out": 0.0, "doubtful": 0.15, "questionable": 0.5, "day to day": 0.6, "probable": 0.9, "available": 1.0}
BOX = os.path.join(pl.CACHE, "box")


def _rows(page, table_id):
    i = page.find(f'id="{table_id}"')
    if i < 0: return []
    tb = page[i:page.find("</table>", i)]
    out = []
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S):
        pid = re.search(r'data-append-csv="([^"]+)"', r)
        if not pid: continue
        cells = {k: html.unescape(re.sub(r"<[^>]+>", "", v)).strip()
                 for k, v in re.findall(r'data-stat="([^"]+)"(?:[^>"]|"[^"]*")*>(.*?)</t[hd]>', r, re.S)}
        cells["pid"] = pid.group(1)
        out.append(cells)
    return out


def _minutes(s):
    if not s or ":" not in s: return 0.0
    m, sec = s.split(":"); return int(m) + int(sec) / 60


def box_links(today):
    """(date, away_short, home_short, box id) for every played game in the cached schedule pages."""
    out = []
    for m in pl.MONTHS:
        path = os.path.join(pl.CACHE, f"sched_{m}.html")
        if not os.path.exists(path): continue
        page = open(path, encoding="utf-8").read()
        i = page.find('id="schedule"'); tb = page[i:page.find("</table>", i)]
        for r in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S):
            b = re.search(r"/boxscores/(\w+)\.html", r)
            if not b: continue
            c = {k: html.unescape(re.sub(r"<[^>]+>", "", v)).strip() for k, v in re.findall(r'data-stat="([^"]+)"[^>]*>(.*?)</t[hd]>', r, re.S)}
            try: d = dt.datetime.strptime(c["date_game"], "%a, %b %d, %Y").date()
            except (KeyError, ValueError): continue
            if d >= today: continue
            out.append((d, pl.FULL2SHORT.get(c["visitor_team_name"]), pl.FULL2SHORT.get(c["home_team_name"]), b.group(1)))
    return out


def build_player_games(today, refresh=False):
    """Fetch any box scores not yet cached and write data/player_games.csv."""
    os.makedirs(BOX, exist_ok=True)
    links = box_links(today); rows = []
    short_of = {ab: v[1] for ab, v in pl.TEAMS.items()}
    new = sum(1 for *_, b in links if not os.path.exists(os.path.join(BOX, b + ".html")))
    if new: print(f"    fetching {new} new box scores (about {new * pl.DELAY / 60:.0f} min)")
    for d, away, home, bid in links:
        page = pl.fetch(f"https://www.basketball-reference.com/boxscores/{bid}.html", os.path.join("box", bid + ".html"), 24 * 365 * 10, refresh)
        abbrs = re.findall(r'id="box-([A-Z]{3})-game-basic"', page)
        for ab in abbrs:
            adv = {r["pid"]: r for r in _rows(page, f"box-{ab}-game-advanced")}
            for r in _rows(page, f"box-{ab}-game-basic"):
                mp = _minutes(r.get("mp"))
                if mp <= 0: continue
                bpm = adv.get(r["pid"], {}).get("bpm", "")
                rows.append(dict(date=d.isoformat(), away=away, home=home, team=short_of[ab], pid=r["pid"],
                                 player=r.get("player", ""), mp=round(mp, 2), bpm=bpm if bpm not in ("",) else ""))
    path = os.path.join(pl.DATA, "player_games.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "away", "home", "team", "pid", "player", "mp", "bpm"]); w.writeheader(); w.writerows(rows)
    return rows


def load_player_games():
    path = os.path.join(pl.DATA, "player_games.csv")
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["date"] = dt.date.fromisoformat(r["date"]); r["mp"] = float(r["mp"])
        r["bpm"] = float(r["bpm"]) if r["bpm"] not in ("", None) else None
    return rows


def prior_bpm(max_age_h=24 * 30, refresh=False):
    """Last season's BPM by player id (minutes-weighted over stints)."""
    page = pl.fetch(f"https://www.basketball-reference.com/leagues/NBA_{pl.SEASON - 1}_advanced.html", "adv_prev.html", max_age_h, refresh)
    acc = {}
    for r in _rows(page, "advanced"):
        try: mp, bpm = float(r.get("mp", 0)), float(r.get("bpm", ""))
        except ValueError: continue
        if r.get("team_name_abbr", r.get("team_id", "")) in ("TOT", "2TM", "3TM", "4TM"): continue
        a = acc.setdefault(r["pid"], [0.0, 0.0]); a[0] += mp; a[1] += mp * bpm
    return {p: (a[1] / a[0] if a[0] else REPL, a[0]) for p, a in acc.items()}


# ---------------------------------------------------------------- model pieces
def player_table(PG, on, prior):
    """Per player, from games strictly before `on`: shrunk BPM, recent MPG, current team, last game date."""
    P = {}
    for r in PG:
        if r["date"] >= on: continue
        p = P.setdefault(r["pid"], dict(name=r["player"], min=0.0, bpm_min=0.0, wmp=0.0, wn=0.0, team=None, last=None))
        if r["bpm"] is not None:
            p["min"] += r["mp"]; p["bpm_min"] += r["mp"] * r["bpm"]
        w = 0.5 ** ((on - r["date"]).days / pl.HALF_LIFE)
        p["wmp"] += w * r["mp"]; p["wn"] += w
        if p["last"] is None or r["date"] >= p["last"]: p["last"], p["team"] = r["date"], r["team"]
    for pid, p in P.items():
        pb, pm = prior.get(pid, (REPL, 0.0))
        wprior = PRIOR_MIN * min(1.0, pm / 1000) if pid in prior else PRIOR_MIN
        p["bpm"] = (p["bpm_min"] + wprior * pb) / (p["min"] + wprior)
        p["mpg"] = p["wmp"] / p["wn"] if p["wn"] else 0.0
        p["value"] = (p["bpm"] - REPL) * p["mpg"] / 48
    return P


def presence(PG, G, on, team):
    """Recency-weighted share of `team`'s games before `on` that each player played."""
    tg = [(g["date"], g["away"], g["home"]) for g in G if g["date"] < on and team in (g["away"], g["home"])]
    W = {k: 0.5 ** ((on - k[0]).days / pl.HALF_LIFE) for k in tg}
    tot = sum(W.values()) or 1.0
    pres = {}
    for r in PG:
        if r["team"] != team: continue
        k = (r["date"], r["away"], r["home"])
        if k in W: pres[r["pid"]] = pres.get(r["pid"], 0.0) + W[k] / tot
    return pres


def delta(P, pres, avail):
    """Availability adjustment for one team (points per 100 possessions). avail: pid -> 0..1."""
    return K * sum(P[pid]["value"] * (avail.get(pid, 0.0) - pres.get(pid, 0.0)) for pid in set(pres) | set(avail) if pid in P)


# ---------------------------------------------------------------- today's availability
def _norm(name):
    name = html.unescape(name).lower()
    name = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", name)
    return re.sub(r"[^a-z]", "", name)


def injuries(max_age_h, refresh):
    """name-key -> (team_short, availability, description) from Basketball-Reference's injury list."""
    page = pl.fetch("https://www.basketball-reference.com/friv/injuries.fcgi", "injuries.html", max_age_h, refresh)
    out = {}
    i = page.find('id="injuries"'); tb = page[i:page.find("</table>", i)]
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S):
        c = {k: html.unescape(re.sub(r"<[^>]+>", "", v)).strip() for k, v in re.findall(r'data-stat="([^"]+)"[^>]*>(.*?)</t[hd]>', r, re.S)}
        if not c.get("player") or c["player"] == "Player": continue
        desc = c.get("note", "")
        status = desc.split("(")[0].split(" - ")[0].strip().lower()
        out[_norm(c["player"])] = (pl.FULL2SHORT.get(c.get("team_name", ""), c.get("team_name", "")), STATUS_AVAIL.get(status, 0.0), desc)
    return out


def manual_overrides():
    """availability.csv (optional): date,team,player,status   e.g. 2026-12-06,Lakers,Luka Doncic,out
    Use it for late scratches, rest days and anything newer than the injury list. status: out, doubtful,
    questionable, probable, available, or a number between 0 and 1."""
    path = os.path.join(pl.HERE, "availability.csv"); out = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            s = (r.get("status") or "").strip().lower()
            try: a = float(s)
            except ValueError: a = STATUS_AVAIL.get(s)
            if a is not None: out[(r["date"], _norm(r["player"]))] = a
    return out


def expected_availability(P, team, on, inj, manual, recent_days=21):
    """Players who last played for `team` within `recent_days`, minus injuries and manual overrides.
    A player traded away counts for his new team, since `team` in P is where he played last."""
    avail, notes = {}, []
    for pid, p in P.items():
        if p["team"] != team or (on - p["last"]).days > recent_days: continue
        key = _norm(p["name"]); a = 1.0
        if key in inj: a = inj[key][1]
        if (on.isoformat(), key) in manual: a = manual[(on.isoformat(), key)]
        avail[pid] = a
        if a < 1.0 and p["value"] > 0.3: notes.append(f"{p['name']} {a:.0%}")
    return avail, notes


if __name__ == "__main__":
    today = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.date.today()
    rows = build_player_games(today)
    print(f"{len(rows)} player-game rows written")
