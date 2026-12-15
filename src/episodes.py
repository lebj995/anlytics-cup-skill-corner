"""Step 3. Pressure episodes in the own half (start, pressers, pressure line, outcome within 8 s, structure at 0.5 s).
Output: outputs/episodes.parquet"""
import json, os, numpy as np, pandas as pd, itertools
from multiprocessing import Pool
from common import DATA as BASE, OUT, PMAP, MATCHES
def closed(A,B,opp,thr=1.5):
    u=B-A; L=u@u
    if L==0 or len(opp)==0: return False
    t=((opp-A)@u)/L; d=np.linalg.norm(opp-(A+np.outer(t,u)),axis=1)
    return bool(((t>0.05)&(t<0.95)&(d<thr)).any())
def load_tracking(m):
    fr={}
    with open(f'{BASE}/{m}/{m}_tracking_extrapolated.jsonl') as fh:
        for l in fh:
            r=json.loads(l)
            if r['period'] is None: continue
            b=r['ball_data']; fr[r['frame']]=({p['player_id']:(p['x'],p['y']) for p in r['player_data']},r['period'],(b['x'],b['y']) if b and b.get('x') is not None else None)
    return fr
def run(m):
    d=pd.read_csv(f'{BASE}/{m}/{m}_dynamic_events.csv',low_memory=False)
    meta=json.load(open(f'{BASE}/{m}/{m}_match.json')); team={p['id']:p['team_id'] for p in meta['players']}
    name={p['id']:(p.get('short_name') or f"{p['first_name'][0]}. {p['last_name']}") for p in meta['players']}
    home=meta['home_team']['id']; hs=meta['home_team_side']
    tname={meta['home_team']['id']:meta['home_team']['short_name'],meta['away_team']['id']:meta['away_team']['short_name']}
    S=lambda tm,per: 1 if ((tm==home)==(hs[int(per)-1]=='left_to_right')) else -1
    FR=load_tracking(m)
    pos=d[d.event_type=='player_possession'].sort_values('frame_start').reset_index(drop=True)
    og=d[d.event_type=='passing_option'].groupby('associated_player_possession_event_id')
    rows=[]; last={}
    for i,e in pos.iterrows():
        p=PMAP.get(e.overall_pressure_start,np.nan)
        if not(p>=1) or not(e.x_start<0) or e.frame_start<last.get(e.team_id,-10**9)+80: continue
        t0=int(e.frame_start); car=int(e.player_id); tm=e.team_id
        if t0 not in FR or car not in FR[t0][0]: continue
        s=S(tm,e.period); P0=FR[t0][0]; C0=np.array(P0[car])
        press=[k for k,v in P0.items() if team.get(k) not in (tm,None) and np.hypot(v[0]-C0[0],v[1]-C0[1])<10]
        if not press: continue
        last[tm]=t0
        # esito entro 8 s
        out='neutra'; tloss=np.nan; path=[name.get(car,str(car))]; exitf=np.nan
        for j in range(i+1,len(pos)):
            q=pos.iloc[j]
            if q.frame_start>t0+80: break
            if q.team_id!=tm: out='persa'; tloss=(q.frame_start-t0)/10; break
            path.append(name.get(int(q.player_id),'?'))
            f=int(q.frame_start)
            if f in FR and int(q.player_id) in FR[f][0]:
                Pf=FR[f][0]; xr=s*Pf[int(q.player_id)][0]; xl=max(s*Pf[k][0] for k in press if k in Pf) if any(k in Pf for k in press) else np.inf
                if xr>xl+1:
                    out='uscita sotto pressione' if PMAP.get(q.overall_pressure_start,0)>=2 else 'uscita pulita'; exitf=f; break
        # struttura a 0,5 s
        f1=min(t0+5,int(e.frame_end))
        if f1 not in FR or car not in FR[f1][0]: f1=t0
        P1=FR[f1][0]; C1=np.array(P1[car])
        opp=np.array([v for k,v in P1.items() if team.get(k) not in (tm,None)])
        L1=max(s*P1[k][0] for k in press if k in P1)
        opts={}
        if e.event_id in og.groups:
            o=og.get_group(e.event_id); o=o[(o.frame_start<=f1)&(o.frame_end>=f1)]
            opts={int(k):x for k,x in zip(o.player_id,o.xpass_completion) if int(k) in P1 and team.get(int(k))==tm}
        open_=[k for k in opts if not closed(C1,np.array(P1[k]),opp)]
        links=[(a,b) for a,b in itertools.combinations(open_,2) if np.linalg.norm(np.array(P1[a])-np.array(P1[b]))<25 and not closed(np.array(P1[a]),np.array(P1[b]),opp)]
        beyond=[k for k in open_ if s*P1[k][0]>L1+1]
        dn=np.linalg.norm(opp-C1,axis=1)
        per=int(e.period); sec=t0/10-(meta['match_periods'][per-1]['start_frame']/10 if 'match_periods' in meta and isinstance(meta['match_periods'],list) and 'start_frame' in meta['match_periods'][per-1] else 0)
        rows.append(dict(match=m,event_id=e.event_id,team=tname[tm],team_id=tm,period=per,frame0=t0,frame1=f1,frame_exit=exitf,
            carrier=name.get(car,str(car)),carrier_id=car,phase=e.team_in_possession_phase_type,p=p,
            x=e.x_start,y=e.y_start,n_press=len(press),press_ids=','.join(map(str,press)),
            opp10=int((dn<10).sum()),d_nearest=dn.min(),k_open=len(open_),n_links=len(links),n_beyond=len(beyond),
            triangolo=int(len(links)>0),open_ids=','.join(map(str,open_)),beyond_ids=','.join(map(str,beyond)),
            links=';'.join(f'{a}-{b}' for a,b in links),xpass_open=np.nanmean([opts[k] for k in open_]) if open_ else np.nan,
            esito=out,t_persa=tloss,percorso=' > '.join(path),side=s))
    return rows
if __name__=='__main__':
    with Pool(2) as pl: out=pl.map(run,MATCHES())
    E=pd.DataFrame([r for o in out for r in o]); E.to_parquet(f'{OUT}/episodes.parquet')
    E['org']=E.phase.isin(['build_up','create'])
    print('episodi:',len(E),' organizzati:',int(E.org.sum()))
    print(E[E.org].esito.value_counts(normalize=True).round(3).to_dict())
    print(E.esito.value_counts(normalize=True).round(3).to_dict())
