# Projections for upcoming games with the Round 5 formula:
#   pts_A = Poss * (OffEff_A + DefEff_B) / 200 + H_A,  weights 0.5^(days ago / 30), H = +/-0.65
import csv, datetime as dt, sys
G = list(csv.DictReader(open('season_games_full.csv')))
PACE = {r['team']: float(r['pace']) for r in csv.DictReader(open('team_pace.csv'))}
def d(s): return dt.date(2026, int(s[:2]), int(s[2:]))
def eff(team, on, half=30):
    num = den = 0.0
    for g in G:
        if team not in (g['away'], g['home']): continue
        w = 0.5 ** ((on - d(g['slate'])).days / half)
        s = 48/53 if g['nq'] != '4' else 1.0
        me, opp = (g['away'], g['home']) if g['away'] == team else (g['home'], g['away'])
        pts_for = int(g['atot'] if g['away'] == team else g['htot']) * s
        pts_ag = int(g['htot'] if g['away'] == team else g['atot']) * s
        poss = (PACE[me] + PACE[opp]) / 2
        num_f = w * pts_for; num_a = w * pts_ag
        num += num_f; den += w * poss
        eff.__dict__.setdefault('ag', {}).setdefault(team, 0)
        eff.ag[team] += num_a
    off = 100 * num / den; de = 100 * eff.ag.pop(team) / den
    return off, de
# upcoming: (US date, away, home, cup?, market spread for home (neg = home favoured), market total)
UP = [('1204', '76ers', 'Hawks', True, +1.5, 226.5),
      ('1204', 'Spurs', 'Mavericks', True, +8.5, 224.5),
      ('1205', 'Celtics', 'Pistons', True, +2.5, 207.5),
      ('1205', 'Grizzlies', 'Trail Blazers', True, -4.5, 224.5)]
print(f"{'Game (away @ home)':30} {'Away':>6} {'Home':>6} {'Total':>6} {'Margin(H)':>9} | {'Market spread(H)':>16} {'Mkt total':>9} | Winner")
for s, a, h, cup, mk_sp, mk_tot in UP:
    on = d(s); oa, da = eff(a, on); oh, dh = eff(h, on)
    poss = (PACE[a] + PACE[h]) / 2
    pa = poss * (oa + dh) / 200 - 0.65
    ph = poss * (oh + da) / 200 + 0.65
    print(f"{a+' @ '+h:30} {pa:6.1f} {ph:6.1f} {pa+ph:6.1f} {ph-pa:+9.1f} | {h} {mk_sp:+.1f}".ljust(80) + f" {mk_tot:9.1f} | {h if ph>pa else a}")
    if cup: print(f"{'':30} with Cup adj (-2.1 each): total {pa+ph-4.2:.1f}")
