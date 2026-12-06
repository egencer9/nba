import csv, statistics as st
from collections import defaultdict
G=list(csv.DictReader(open('q1_games.csv')))
MIN=4
for_=defaultdict(list); ag=defaultdict(list)
rows=[]
for g in G:
    a,h=g['away'],g['home']; aq,hq=int(g['away_q1']),int(g['home_q1'])
    if min(len(for_[a]),len(for_[h]))>=MIN:
        pa=(st.mean(for_[a])+st.mean(ag[h]))/2   # team off + opp def
        ph=(st.mean(for_[h])+st.mean(ag[a]))/2
        ba=st.mean(for_[a]); bh=st.mean(for_[h])  # baseline: own avg only
        rows.append((g['type'],pa,aq,ba,ph,hq,bh))
    for_[a].append(aq); ag[a].append(hq); for_[h].append(hq); ag[h].append(aq)
def rep(name,rs):
    e=[];b=[];be=[];te=[];tb=[]
    for t,pa,aq,ba,ph,hq,bh in rs:
        for p,x,bl in ((pa,aq,ba),(ph,hq,bh)):
            e.append(abs(p-x)); b.append(p-x); be.append(abs(bl-x))
        te.append(abs(pa+ph-aq-hq))
    # also correlation
    xs=[p for t,pa,aq,ba,ph,hq,bh in rs for p in (pa,ph)]; ys=[x for t,pa,aq,ba,ph,hq,bh in rs for x in (aq,hq)]
    r=st.correlation(xs,ys)
    print(f"{name:7} games={len(rs):3} team-MAE={st.mean(e):.2f} bias={st.mean(b):+.2f} baselineMAE={st.mean(be):.2f} corr={r:.2f} total-MAE={st.mean(te):.2f} within5={sum(x<=5 for x in e)/len(e):.0%}")
rep('ALL',rows); rep('NORMAL',[r for r in rows if r[0]=='N']); rep('CUP',[r for r in rows if r[0]=='CUP'])
allq=[int(g[k]) for g in G for k in('away_q1','home_q1')]
print("league mean Q1/team",round(st.mean(allq),2),"sd",round(st.pstdev(allq),2), "-> MAE of always guessing the mean ~", round(st.mean(abs(x-st.mean(allq)) for x in allq),2))
for t in('N','CUP'):
    v=[int(g[k]) for g in G if g['type']==t for k in('away_q1','home_q1')]
    print(t,"mean Q1/team",round(st.mean(v),2),len(v)//2,"games")
