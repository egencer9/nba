import csv, itertools, datetime as dt, statistics as st
import numpy as np
G=list(csv.DictReader(open('season_games.csv')))
teams=sorted({g['away'] for g in G}|{g['home'] for g in G}); T={t:i for i,t in enumerate(teams)}; n=len(teams)
N=len(G)
def day(g): return (dt.date(2026,int(g['slate'][:2]),int(g['slate'][2:]))-dt.date(2026,10,21)).days
A=np.array([int(g['atot']) for g in G],float); H=np.array([int(g['htot']) for g in G],float)
ot=np.array([g['nq']=='5' for g in G]); f=np.where(ot,48/53,1.0); A*=f; H*=f   # strip OT inflation
ai=np.array([T[g['away']] for g in G]); hi=np.array([T[g['home']] for g in G]); cup=np.array([g['type']=='C' for g in G],float)
days=np.array([day(g) for g in G])
# rest: previous game's slate for each team (by file order)
last={}; rest_a=np.zeros(N); rest_h=np.zeros(N)
for i,g in enumerate(G):
    for t,arr in ((g['away'],rest_a),(g['home'],rest_h)):
        d=days[i]-last[t] if t in last else 3
        arr[i]=min(d,4)
    last[g['away']]=days[i]; last[g['home']]=days[i]
b2b_a=(rest_a<=1).astype(float); b2b_h=(rest_h<=1).astype(float)
print('games',N,'b2b rate away',b2b_a.mean().round(2),'home',b2b_h.mean().round(2))
cnt=np.zeros(n); test=[]
for i in range(N):
    if min(cnt[ai[i]],cnt[hi[i]])>=5: test.append(i)
    cnt[ai[i]]+=1; cnt[hi[i]]+=1
sp=len(test)//2; tune,hold=test[:sp],test[sp:]
print('test games',len(test),'tune',len(tune),'holdout',len(hold))

def ridge(X,y,w,pen):
    Xw=X*w[:,None]; M=X.T@Xw+np.diag(pen); return np.linalg.solve(M,Xw.T@y if False else X.T@(w*y))
def weights(idx,i,half): return np.ones(len(idx)) if half is None else 0.5**((i-idx)/half)

# --- Model C: team-score ridge (off/def/home/[rest]/[cup]) ---
def feats_scores(rest,usecup):
    rows=[];ys=[];gi=[]
    cols=2+2*n+(2 if rest else 0)+(1 if usecup else 0)
    X=np.zeros((2*N,cols)); y=np.zeros(2*N); gidx=np.zeros(2*N,int)
    for i in range(N):
        for k,(o,d,hm,pts,b_o,b_d) in enumerate(((ai[i],hi[i],0,A[i],b2b_a[i],b2b_h[i]),(hi[i],ai[i],1,H[i],b2b_h[i],b2b_a[i]))):
            r=2*i+k; X[r,0]=1; X[r,1]=hm; X[r,2+o]=1; X[r,2+n+d]=1; c=2+2*n
            if rest: X[r,c]=b_o; X[r,c+1]=b_d; c+=2
            if usecup: X[r,c]=cup[i]
            y[r]=pts; gidx[r]=i
    return X,y,gidx
def predC(X,y,gidx,lam,half,i,rest,usecup):
    m=gidx<i; idx=gidx[m]; w=weights(idx,i,half)
    p=X.shape[1]; pen=np.full(p,lam); pen[0]=pen[1]=1e-6
    if rest or usecup: pen[2+2*n:]=1.0
    b=ridge(X[m],y[m],w,pen)
    return X[2*i]@b, X[2*i+1]@b
# --- Model D: margin ridge + total ridge ---
def build_margin(rest,usecup):
    p=1+n+(1 if rest else 0)+(1 if usecup else 0)
    X=np.zeros((N,p)); y=H-A
    for i in range(N):
        X[i,0]=1; X[i,1+hi[i]]+=1; X[i,1+ai[i]]-=1
        c=1+n
        if rest: X[i,c]=b2b_h[i]-b2b_a[i]; c+=1
    return X,y
def build_total(usecup):
    p=1+n+(1 if usecup else 0)
    X=np.zeros((N,p)); y=H+A
    for i in range(N):
        X[i,0]=1; X[i,1+hi[i]]+=1; X[i,1+ai[i]]+=1
        if usecup: X[i,1+n]=cup[i]
    return X,y
def predD(i,lam_m,lam_t,half,Xm,ym,Xt,yt,rest,usecup):
    idx=np.arange(i); w=weights(idx,i,half)
    pm=np.full(Xm.shape[1],lam_m); pm[0]=1e-6
    pt=np.full(Xt.shape[1],lam_t); pt[0]=1e-6
    if rest: pm[1+n]=1.0
    if usecup: pt[1+n]=1.0
    bm=ridge(Xm[:i],ym[:i],w,pm); bt=ridge(Xt[:i],yt[:i],w,pt)
    m=Xm[i]@bm; t=Xt[i]@bt
    return (t-m)/2,(t+m)/2   # away, home

def metrics(P,idxs):
    pa=np.array([P[i][0] for i in idxs]); ph=np.array([P[i][1] for i in idxs])
    aa=A[idxs]; hh=H[idxs]
    e=np.concatenate([np.abs(pa-aa),np.abs(ph-hh)])
    tot=np.abs((pa+ph)-(aa+hh)).mean(); mar=np.abs((ph-pa)-(hh-aa)).mean()
    win=(((ph-pa)>0)==((hh-aa)>0)).mean()
    return dict(team=e.mean(),total=tot,margin=mar,win=win)

# --- baselines ---
def baselines(i):
    pr=np.arange(i); lg=np.concatenate([A[pr],H[pr]]).mean()
    def avg(t,k):  # k 'for' or 'against'
        v=[]
        for j in pr:
            if ai[j]==t: v.append(A[j] if k=='f' else H[j])
            elif hi[j]==t: v.append(H[j] if k=='f' else A[j])
        return np.mean(v)
    return lg,avg
PB={'league':{}, 'orig':{}}
for i in test:
    lg,avg=baselines(i)
    PB['league'][i]=(lg,lg)
    PB['orig'][i]=((avg(ai[i],'f')+avg(hi[i],'a'))/2,(avg(hi[i],'f')+avg(ai[i],'a'))/2)
def show(name,P):
    t=metrics(P,np.array(tune)) if all(i in P for i in tune) else None
    h=metrics(P,np.array(hold))
    print(f"{name:34} tune team MAE {t['team']:.2f} | HOLD team {h['team']:.2f} total {h['total']:.2f} margin {h['margin']:.2f} winner {h['win']:.0%}")
    return h
print('\n== baselines (holdout = last %d games) =='%len(hold))
show('league mean (no home)',PB['league']); show('original formula (avg off+opp def)/2',PB['orig'])
hm=np.mean(H[:200]-A[:200]); print(f"  (avg home margin in data: {np.mean(H-A):+.2f}; home win rate {np.mean(H>A):.0%} -> 'always home' accuracy)")

# --- tune each model on first half, evaluate on second ---
results={}
def tune_model(name,gen,grid):
    best=None
    for cfg in grid:
        P={i:gen(i,*cfg) for i in tune}
        s=metrics(P,np.array(tune))['team']
        if best is None or s<best[0]: best=(s,cfg)
    cfg=best[1]; P={i:gen(i,*cfg) for i in test}
    print(f"\n[{name}] tuned cfg {cfg}"); results[name]=P; show(name,P); return P
lams=(0.5,1,2,3,5,10,20,40); halves=(None,120,240)
for rest,usecup,label in ((False,False,'C: off/def ridge+home'),(True,True,'C+: +rest +cup')):
    X,y,gi=feats_scores(rest,usecup)
    tune_model(label,lambda i,lam,half:predC(X,y,gi,lam,half,i,rest,usecup),list(itertools.product(lams,halves)))
for rest,usecup,label in ((False,False,'D: margin+total ridge'),(True,True,'D+: +rest +cup')):
    Xm,ym=build_margin(rest,usecup); Xt,yt=build_total(usecup)
    tune_model(label,lambda i,lm,lt,half:predD(i,lm,lt,half,Xm,ym,Xt,yt,rest,usecup),list(itertools.product((1,2,5,10,20),(1,2,5,10,20),halves)))
# ensemble
for a_,b_ in (('C: off/def ridge+home','D: margin+total ridge'),('C+: +rest +cup','D+: +rest +cup')):
    P={i:tuple((np.array(results[a_][i])+np.array(results[b_][i]))/2) for i in test}
    results['ENS('+a_[:2]+'+'+b_[:2]+')']=P; show('ENSEMBLE '+a_[:2]+'+'+b_[:2],P)
import pickle; pickle.dump((test,tune,hold,results,PB),open('/private/tmp/claude-501/-Users-ege-Desktop-Sorted-Files-Projects-nba/a97e7600-bb2f-45db-87c1-0b95857be79d/scratchpad/res.pkl','wb'))
# cup vs normal and calibration for best ensemble
best='ENS(C++D+)' if 'ENS(C++D+)' in results else list(results)[-1]
P=results[best]; hh=np.array(hold)
for lab,msk in (('normal',cup[hh]==0),('cup',cup[hh]==1)):
    s=hh[msk]; print(f"\n{best} on holdout {lab}: n={len(s)}",{k:round(float(v),2) for k,v in metrics(P,s).items()})
pa=np.array([P[i][0] for i in hh]);ph=np.array([P[i][1] for i in hh])
print("bias team pts:",round(float(np.concatenate([pa-A[hh],ph-H[hh]]).mean()),2),"| corr(pred margin,actual margin):",round(float(np.corrcoef(ph-pa,H[hh]-A[hh])[0,1]),2),"| corr(pred total,actual total):",round(float(np.corrcoef(ph+pa,H[hh]+A[hh])[0,1]),2))
