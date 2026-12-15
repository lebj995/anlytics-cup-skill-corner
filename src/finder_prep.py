# Prepara gli elementi delle 4 lenti e le loro gemelle
"""Step 6a. Moment finder: items of the four lenses, matched twins and population estimates."""
import numpy as np, pandas as pd, json, os, statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
from common import DATA as BASE, OUT
S=pd.read_parquet(f'{OUT}/motifs.parquet'); S=S[S.k_open.isin([2,3,4])].dropna(subset=['p','xpass_open']).reset_index(drop=True)
S['high']=(S.edges_open/S.k_open.map({2:1,3:3,4:6})>0.5).astype(int)
CONS=dict(xp=0.1,dc=5,o=2,x=15,y=15,dn=3)
def match(D,sel,seed):
    T=np.where(sel&(D.high==1))[0]; Cc=np.where(sel&(D.high==0))[0]
    T=np.random.default_rng(seed).permutation(T); used=np.zeros(len(Cc),bool); P=[]
    a={k:D[k].values.astype(float) for k in ['p','k_open','opp10','x_start','y_start','d_nearest_opp','xpass_open','d_car_open']}; cv={k:v[Cc] for k,v in a.items()}
    for t in T:
        m=(~used)&(cv['p']==a['p'][t])&(cv['k_open']==a['k_open'][t]); dist=np.zeros(len(Cc))
        for k,tol in [('opp10',CONS['o']),('x_start',CONS['x']),('y_start',CONS['y']),('d_nearest_opp',CONS['dn']),('xpass_open',CONS['xp']),('d_car_open',CONS['dc'])]:
            dd=np.abs(cv[k]-a[k][t]); m&=dd<=tol; dist+=(dd/max(tol,.5))**2
        if not m.any(): continue
        dist[~m]=np.inf; j=int(np.argmin(dist)); used[j]=True; P.append((t,Cc[j]))
    return np.array(P)
def effect(D,sel,o):
    es=[];lo=[];hi=[];sg=0;n=[]
    for s in range(5):
        P=match(D,sel,s); n.append(len(P)); dd=(D[o].values[P[:,0]]-D[o].values[P[:,1]])*100
        bs=dd[np.random.default_rng(100+s).integers(0,len(dd),(1000,len(dd)))].mean(1); l,h=np.percentile(bs,[2.5,97.5])
        es.append(dd.mean()); lo.append(l); hi.append(h); sg+=int(l>0 or h<0)
    return dict(est=float(round(np.mean(es),1)),lo=float(round(np.mean(lo),1)),hi=float(round(np.mean(hi),1)),pairs=int(np.mean(n)),sig=bool(sg>=4))
pr=(S.p>=1).values
SEL={'L1':pr&(S.k_open==2).values,'L3a':pr&(S.k_open==3).values,'L3b':(S.p==0).values}
EFF={'L1':effect(S,SEL['L1'],'loss'),'L1b':effect(S,SEL['L1'],'opp_poss_5s'),'L3a':effect(S,SEL['L3a'],'lb'),'L3b':effect(S,SEL['L3b'],'lb')}
print(EFF)
snap=[]
P=match(S,SEL['L1'],0); tw=dict(zip(P[:,1],P[:,0]))
for i in np.where(SEL['L1']&(S.high==0).values)[0]: snap.append(dict(lens='L1',i=int(i),twin=int(tw[i]) if i in tw else None))
P=match(S,SEL['L3a'],0)
for t,c in P:
    if S.lb[t]==0: snap.append(dict(lens='L3a',i=int(t),twin=int(c)))
P=match(S,SEL['L3b'],0)
for t,c in P:
    if S.lb[t]==0 and S.lb[c]==1: snap.append(dict(lens='L3b',i=int(t),twin=int(c)))
# lente 2: episodi
E=pd.read_parquet(f'{OUT}/episodes.parquet').reset_index(drop=True); E['org']=E.phase.isin(['build_up','create'])
E['pulita']=(E.esito=='uscita pulita').astype(int); E['ay']=E.y.abs(); E['nb']=E.n_beyond.clip(0,3)
Z=E[E.org]; r=smf.ols('pulita ~ nb + C(p) + x + I(x**2) + ay + opp10 + d_nearest + k_open + C(team)',Z).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(Z.match)[0]})
EFF['L2']=dict(est=float(round(r.params.nb*100,1)),lo=float(round((r.params.nb-1.96*r.bse.nb)*100,1)),hi=float(round((r.params.nb+1.96*r.bse.nb)*100,1)),n=len(Z),sig=bool(r.pvalues.nb<.05))
good=E[(E.n_beyond>0)&(E.esito=='uscita pulita')]
ep=[]
for i,e in E.iterrows():
    if e.esito.startswith('uscita'): continue
    g=good[(good.p==e.p)&((good.x-e.x).abs()<=15)&((good.y-e.y).abs()<=15)&((good.opp10-e.opp10).abs()<=2)&((good.d_nearest-e.d_nearest).abs()<=3)&(good.index!=i)]
    tw=None
    if len(g): tw=int(((g.x-e.x)**2/225+(g.y-e.y)**2/225+(g.opp10-e.opp10)**2/4+(g.d_nearest-e.d_nearest)**2/9).idxmin())
    ep.append(dict(lens='L2',i=int(i),twin=tw))
# lente 4: terzo uomo sotto pressione
M=pd.read_parquet(f'{OUT}/mechanism.parquet'); M=M[(M.kind=='terzo uomo')&(M.link==1)&(M.p>=1)].drop_duplicates(['match','pid'])
EFF['L4']=dict(est=11.6,lo=9.4,hi=13.8,n=7697,sig=True)
fe={}
for m in M.match.unique():
    d=pd.read_csv(f'{BASE}/{m}/{m}_dynamic_events.csv',low_memory=False,usecols=['event_id','frame_end','team_id','period','player_id','event_type'])
    fe[m]=d[d.event_type=='player_possession'].set_index('event_id')
L4=[dict(lens='L4',match=r.match,f=int(fe[r.match].loc[r.pid,'frame_end']),team_id=int(fe[r.match].loc[r.pid,'team_id']),period=int(fe[r.match].loc[r.pid,'period']),carrier=int(fe[r.match].loc[r.pid,'player_id'])) for r in M.itertuples()]
S.to_parquet(f'{OUT}/finder_snapshots.parquet'); json.dump(dict(eff=EFF,snap=snap,ep=ep,l4=L4),open(f'{OUT}/finder_prep.json','w'))
print({k:sum(1 for x in snap if x['lens']==k) for k in ['L1','L3a','L3b']},'L2',len(ep),'L4',len(L4)); print(EFF['L2'])
