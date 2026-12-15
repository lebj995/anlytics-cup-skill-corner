"""Step 6c. Moment finder: index of moments with outcomes, twins and similarity grade."""
import json, os, pandas as pd, numpy as np
from common import DATA as BASE, OUT
PR=json.load(open(f'{OUT}/finder_prep.json')); S=pd.read_parquet(f'{OUT}/finder_snapshots.parquet'); E=pd.read_parquet(f'{OUT}/episodes.parquet').reset_index(drop=True); G=json.load(open(f'{OUT}/clipmeta.json'))
NM={};TN={}
for m in S.match.unique():
    meta=json.load(open(f'{BASE}/{m}/{m}_match.json'))
    NM.update({p['id']:p['short_name'] for p in meta['players']}); TN[meta['home_team']['id']]=meta['home_team']['short_name']; TN[meta['away_team']['id']]=meta['away_team']['short_name']
sid=lambda r:f"{r.match}_{int(r.snap_frame)}_{int(r.team)}"; eid=lambda r:f"{r.match}_{int(r.frame1)}_{int(r.team_id)}"
def shape(r): return f"{int(r.k_open)} opzioni libere, {int(r.edges_open)} collegamenti"
ORGP={'build_up','create','finish'}
def V(r):
    return dict(p=int(r.p),o=int(r.opp10),dn=round(float(r.d_nearest_opp),1),x=round(float(r.x_start),1),y=round(float(r.y_start),1),xp=round(float(r.xpass_open),2),dc=round(float(r.d_car_open),1),ph=r.phase)
def VE(r):
    return dict(p=int(r.p),o=int(r.opp10),dn=round(float(r.d_nearest),1),x=round(float(r.x),1),y=round(float(r.y),1),xp=None if pd.isna(r.xpass_open) else round(float(r.xpass_open),2),nb=int(r.n_beyond),ph=r.phase)
def sim(a,b,snap=True):
    strict=abs(a['o']-b['o'])<=1 and abs(a['dn']-b['dn'])<=2 and abs(a['x']-b['x'])<=10 and abs(a['y']-b['y'])<=12
    if snap: strict=strict and abs(a['xp']-b['xp'])<=0.05 and abs(a['dc']-b['dc'])<=3
    same=(a['ph'] in ORGP)==(b['ph'] in ORGP)
    return 'alta' if strict and same else ('media' if strict or same else 'bassa')
items=[]
for x in PR['snap']:
    r=S.iloc[x['i']]; c=sid(r); tw=S.iloc[x['twin']] if x['twin'] is not None else None
    it=dict(L=x['lens'],c=c,m=r.match,team=TN[r.team],car=NM.get(int(r.carrier),''),t=G[c]['t'],lab=G[c]['lab'],p=int(r.p),
            loss=int(r.loss),a5=int(r.opp_poss_5s),lb=int(r.lb),shape=shape(r),org=r.phase in ('build_up','create','finish'),phase=r.phase,
            ghost=(f"{G[c]['gname']} {G[c]['ghost']['d']} m" if G[c]['ghost'] else None),v=V(r))
    if tw is not None:
        tc=sid(tw); it.update(tv=V(tw),sim=sim(V(r),V(tw)),tw=tc,tw_t=G[tc]['t'],tw_lab=G[tc]['lab'],tw_team=TN[tw.team],tw_car=NM.get(int(tw.carrier),''),tw_loss=int(tw.loss),tw_a5=int(tw.opp_poss_5s),tw_lb=int(tw.lb),tw_shape=shape(tw))
    items.append(it)
for x in PR['ep']:
    r=E.iloc[x['i']]; c=eid(r)
    it=dict(L='L2',c=c,m=r.match,team=r.team,car=r.carrier,t=G[c]['t'],lab=G[c]['lab'],p=int(r.p),esito=r.esito,tp=None if pd.isna(r.t_persa) else float(r.t_persa),
            nb=int(r.n_beyond),org=r.phase in ('build_up','create'),phase=r.phase,perc=r.percorso,ghost=(f"{G[c]['gname']} {G[c]['ghost']['d']} m" if G[c]['ghost'] else None),v=VE(r))
    if x['twin'] is not None:
        tw=E.iloc[x['twin']]; tc=eid(tw); it.update(tv=VE(tw),sim=sim(VE(r),VE(tw),False),tw=tc,tw_t=G[tc]['t'],tw_lab=G[tc]['lab'],tw_team=tw.team,tw_car=tw.carrier,tw_esito=tw.esito,tw_perc=tw.percorso,tw_nb=int(tw.n_beyond))
    items.append(it)
for x in PR['l4']:
    c=f"{x['match']}_{x['f']}_{x['team_id']}"
    items.append(dict(L='L4',c=c,m=x['match'],team=TN[x['team_id']],car=NM.get(x['carrier'],''),t=G[c]['t'],lab=G[c]['lab'],org=True))
for i in items:
    if i['L']=='L2' and i['nb']>0: i['ghost']=None
json.dump(dict(eff=PR['eff'],items=items),open(os.path.join(os.path.dirname(__file__),'..','tool','data','index.json'),'w'),separators=(',',':'))
print(len(items), pd.Series([i['L'] for i in items]).value_counts().to_dict())
I=pd.DataFrame(items); print('fantasma L1:',I[I.L=='L1'].ghost.notna().mean().round(2),' L2:',I[I.L=='L2'].ghost.notna().mean().round(2),' gemella L1:',I[I.L=='L1'].tw.notna().mean().round(2),' L2:',I[I.L=='L2'].tw.notna().mean().round(2))

print(I.groupby('L').sim.value_counts().unstack().fillna(0).astype(int))
