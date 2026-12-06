# Round 4: test the claim as written, Q1 possessions x Q1 efficiency.
# Pace = Basketball-Reference season pace (as of Dec 3, 2026). It is a season snapshot,
# so it includes the test games (mild lookahead that FAVOURS the pace model).
import csv, statistics as st
import numpy as np
G=list(csv.DictReader(open('season_games_full.csv')))
P={r['team']:float(r['pace']) for r in csv.DictReader(open('team_pace.csv'))}
LP=st.mean(P.values())
for g in G:
    g['aq']=int(g['aq1']); g['hq']=int(g['hq1'])
    g['poss']=(P[g['away']]+P[g['home']])/2/4      # expected Q1 possessions per team
cnt={}; test=[]
for i,g in enumerate(G):
    if min(cnt.get(g['away'],0),cnt.get(g['home'],0))>=5: test.append(i)
    for t in (g['away'],g['home']): cnt[t]=cnt.get(t,0)+1
hold=test[len(test)//2:]
print(f"games {len(G)}, testable {len(test)}, holdout {len(hold)} (same split style as earlier rounds)")

# 1) Does pace explain Q1 scoring at all?
tot=[g['aq']+g['hq'] for g in G]; pp=[g['poss'] for g in G]
print(f"corr(expected Q1 possessions, actual Q1 game total) over all {len(G)} games: {st.correlation(pp,tot):.2f}")

def models(i):
    g=G[i]; pr=G[:i]
    lgq=st.mean([x for r in pr for x in (r['aq'],r['hq'])])
    def hist(t):
        f=[];a=[];pf=[]
        for r in pr:
            if r['away']==t: f.append(r['aq']); a.append(r['hq']); pf.append(r['poss'])
            elif r['home']==t: f.append(r['hq']); a.append(r['aq']); pf.append(r['poss'])
        return np.array(f),np.array(a),np.array(pf)
    out={}
    for side,(o,d,act) in (('a',(g['away'],g['home'],g['aq'])),('h',(g['home'],g['away'],g['hq']))):
        fo,ao,po=hist(o); fd,ad,pd=hist(d)
        orig=(fo.mean()+ad.mean())/2
        # as written: Q1 poss x Q1 off eff (pts/poss in prior Q1s) and x opp Q1 def eff
        oe=fo.sum()/po.sum(); de=ad.sum()/pd.sum()
        written=(g['poss']*oe+g['poss']*de)/2
        lg_eff=lgq/st.mean([r['poss'] for r in pr])
        out.setdefault('league mean',[]).append((lgq,act))
        out.setdefault('league eff x pace (pace only)',[]).append((g['poss']*lg_eff,act))
        out.setdefault('original formula (points only)',[]).append((orig,act))
        out.setdefault('claim as written (poss x eff)',[]).append((written,act))
        # shrunk version: halfway to league average efficiency
        sw=(g['poss']*(oe+lg_eff)/2+g['poss']*(de+lg_eff)/2)/2
        out.setdefault('as written, 50% shrink to league',[]).append((sw,act))
    return out
R={}
for i in hold:
    for k,v in models(i).items(): R.setdefault(k,[]).extend(v)
print(f"\nHoldout, last {len(hold)} games ({2*len(hold)} team-quarters):")
base=np.array([abs(p-a) for p,a in R['league mean']])
for k,v in R.items():
    e=np.array([abs(p-a) for p,a in v]); d=e-base
    se=d.std(ddof=1)/np.sqrt(len(d))
    r=st.correlation([p for p,_ in v],[a for _,a in v]) if k!='league mean' else float('nan')
    print(f"  {k:34} MAE {e.mean():.3f}  vs league mean {d.mean():+.3f} (±{1.96*se:.3f})  corr {r:.2f}")
