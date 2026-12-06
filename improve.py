import csv, itertools, statistics as st
import numpy as np
G=list(csv.DictReader(open('season_games.csv')))
teams=sorted({g['away'] for g in G}|{g['home'] for g in G}); T={t:i for i,t in enumerate(teams)}; n=len(teams)
for g in G:
    for s in('a','h'):
        side='away' if s=='a' else 'home'
        g[s+'q']=int(g[side[0]+'q1' if False else ('aq1' if s=='a' else 'hq1')])
        tot=int(g['atot' if s=='a' else 'htot'])
        g[s+'t']=tot*(48/53) if g['nq']=='5' else tot   # strip OT inflation
        g[s+'t']/=4
        g[s+'t']=float(g[s+'t'])
rows=[]  # per team-score rows: (game_idx, off, def, is_home, q1, fullq)
def mk(i,g):
    a,h=T[g['away']],T[g['home']]
    return [(i,a,h,0,g['aq'],g['at']),(i,h,a,1,g['hq'],g['ht'])]

def fit(prior,col,lam,half,cur):
    # ridge: y = mu + hf*home + off[team] + def[opp]
    p=2+2*n; XtWX=np.zeros((p,p)); XtWy=np.zeros(p)
    for (i,o,d,hm,q,f) in prior:
        y=q if col=='q' else f
        w=1.0 if half is None else 0.5**((cur-i)/half)
        x=np.zeros(p); x[0]=1; x[1]=hm; x[2+o]=1; x[2+n+d]=1
        XtWX+=w*np.outer(x,x); XtWy+=w*y*x
    L=np.eye(p)*lam; L[0,0]=L[1,1]=1e-6
    b=np.linalg.solve(XtWX+L,XtWy); return b
def pred(b,o,d,hm): return b[0]+b[1]*hm+b[2+o]+b[2+n+d]

cnt={t:0 for t in teams}; hist=[]; test=[]
for i,g in enumerate(G):
    if min(cnt[g['away']],cnt[g['home']])>=4: test.append(i)
    cnt[g['away']]+=1; cnt[g['home']]+=1
split=len(test)//2; tune,hold=test[:split],test[split:]
print('games',len(G),'test games',len(test),'(tune',len(tune),'/ holdout',len(hold),')')

def run(idxs,lam,half,w,usehome=True):
    errs=[];detail=[]
    for i in idxs:
        prior=[r for j in range(i) for r in mk(j,G[j])]
        bq=fit(prior,'q',lam,half,i); bf=fit(prior,'f',lam,half,i) if w<1 else None
        g=G[i];a,h=T[g['away']],T[g['home']]
        for (o,d,hm,act) in ((a,h,0,g['aq']),(h,a,1,g['hq'])):
            pq=pred(bq,o,d,hm if usehome else 0)
            if w<1:
                pf=pred(bf,o,d,hm if usehome else 0)
                # full-game rating transferred to Q1 scale
                pf=pf-bf[0]+bq[0]
                p=w*pq+(1-w)*pf
            else: p=pq
            detail.append((g['type'],p,act))
    return detail
def mae(d): return st.mean(abs(p-a) for _,p,a in d)

# reference models on the same test games
def simple(idxs,mode):
    out=[]
    for i in idxs:
        pr=[G[j] for j in range(i)]
        def avgs(team,k):
            v=[];
            for r in pr:
                if r['away']==team: v.append(r['aq'] if k=='f' else r['hq'])
                elif r['home']==team: v.append(r['hq'] if k=='f' else r['aq'])
            return st.mean(v)
        lg=st.mean([x for r in pr for x in (r['aq'],r['hq'])])
        g=G[i]
        for t,o,act in ((g['type'],(g['away'],g['home']),g['aq']),(g['type'],(g['home'],g['away']),g['hq'])):
            p=lg if mode=='league' else (avgs(o[0],'f')+avgs(o[1],'a'))/2 if mode=='orig' else avgs(o[0],'f')
            out.append((t,p,act))
    return out
for name,mode in (('league-mean','league'),('team own avg','own'),('ORIGINAL formula','orig')):
    print(f"{name:20} tune MAE {mae(simple(tune,mode)):.3f}  holdout MAE {mae(simple(hold,mode)):.3f}")

grid=[]
for lam,half,w in itertools.product((5,10,20,40,80,160),(None,150,300),(1.0,0.5,0.25,0.0)):
    grid.append((mae(run(tune,lam,half,w)),lam,half,w))
grid.sort(); print('\nTop configs on tune half:'); 
for g_ in grid[:5]: print(' MAE %.3f lam=%s half=%s w_q1=%s'%g_)
best=grid[0]; _,lam,half,w=best
d=run(hold,lam,half,w); print(f"\nBEST config on holdout: MAE {mae(d):.3f}")
for t in('N','C'):
    dd=[x for x in d if x[0]==t]; print(f"  {t}: n={len(dd)//2} games, MAE {mae(dd):.3f}, bias {st.mean(p-a for _,p,a in dd):+.2f}")
# ablations on holdout with best lam/half
print('\nAblations on holdout (each vs best):')
for label,kw in (('no home term',dict(usehome=False)),):
    print(f"  {label}: MAE {mae(run(hold,lam,half,w,**kw)):.3f}")
print(f"  no recency weighting: MAE {mae(run(hold,lam,None,w)):.3f}")
print(f"  Q1-only (w=1): MAE {mae(run(hold,lam,half,1.0)):.3f}")
print(f"  no shrinkage (lam=0.01): MAE {mae(run(hold,0.01,half,w)):.3f}")
x=[p for _,p,_ in d];y=[a for _,_,a in d];print(f"  corr(pred,actual) best model holdout: {st.correlation(x,y):.2f}")
x=[p for _,p,_ in simple(hold,'orig')];y=[a for _,_,a in simple(hold,'orig')];print(f"  corr original holdout: {st.correlation(x,y):.2f}")
# total Q1 error

print('\nFull-game blend on holdout (lam=40, no recency):')
for w_ in (1.0,0.5,0.25,0.0): print(f"  w_q1={w_}: MAE {mae(run(hold,40,None,w_)):.3f}")
# split-half reliability: do team Q1 scoring averages persist?
import random
for key,label in (('q','Q1 pts scored'),('f','full-game pts/4 scored')):
    a=[];b=[]
    for t in teams:
        v=[(i,(g['aq'] if key=='q' else g['at']) if g['away']==t else (g['hq'] if key=='q' else g['ht'])) for i,g in enumerate(G) if t in (g['away'],g['home'])]
        v=[x for _,x in v]; a.append(st.mean(v[::2])); b.append(st.mean(v[1::2]))
    print(f"  odd/even game split-half corr across teams, {label}: {st.correlation(a,b):.2f}")
