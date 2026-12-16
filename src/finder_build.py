"""Step 6b. Moment finder: 9-second clips from tracking with lanes, links, pressure line and ghost (never offside)."""
import json, os, numpy as np, pandas as pd, itertools, sys
from multiprocessing import Pool
from episodes import load_tracking, closed, BASE
from common import OUT, MATCHES
PR=json.load(open(f'{OUT}/finder_prep.json')); S=pd.read_parquet(f'{OUT}/finder_snapshots.parquet'); E=pd.read_parquet(f'{OUT}/episodes.parquet').reset_index(drop=True)
GM=2.5   # ghost margin: after the move, lanes must be free by at least 2.5 m (not just past the 1.5 m threshold)
DIRS=[np.array([np.cos(a),np.sin(a)]) for a in np.arange(8)*np.pi/4]
def offside(n,s,opp,ball):
    if s*n[0]<=0: return False
    xs=sorted((s*opp[:,0]).tolist(),reverse=True); second=xs[1] if len(xs)>1 else xs[0]
    bx=s*ball[0] if ball is not None else -99
    return s*n[0]>second and s*n[0]>bx
def ghost(kind,P,car,tm,s,team,gk,ball,open_,L=None):
    C=np.array(P[car]); opp=np.array([v for k,v in P.items() if team.get(k) not in (tm,None)]); best=None
    for k,v in P.items():
        if team.get(k)!=tm or k==car or (k in gk and kind!='link'): continue
        v=np.array(v)
        if kind=='link' and np.linalg.norm(v-C)<=35 and not closed(C,v,opp) and not offside(v,s,opp,ball) and any(o!=k and np.linalg.norm(np.array(P[o])-v)<25 and not closed(np.array(P[o]),v,opp) for o in open_):
            continue   # already a free, linked option where he stands: moving him changes nothing
        for dist in range(1,6):
            for u in DIRS:
                n=v+dist*u
                if np.linalg.norm(n-C)>35 or closed(C,n,opp,GM) or offside(n,s,opp,ball) or np.linalg.norm(opp-n,axis=1).min()<3: continue   # clearly free lane, unmarked receiver
                if kind=='link':
                    ok=any(o!=k and np.linalg.norm(np.array(P[o])-n)<25 and not closed(np.array(P[o]),n,opp,GM) for o in open_)
                else:
                    if s*v[0]>L+1 and not closed(C,v,opp): break
                    ok=s*n[0]>L+1
                if ok:
                    c=(dist,-s*u[0],k,n)
                    if best is None or c[:2]<best[:2]: best=c
            if best is not None and best[0]<=dist: break
    return None if best is None else dict(pid=int(best[2]),d=int(best[0]),to=[round(float(best[3][0]*s),1),round(float(best[3][1]*s),1)])
def clips_for(m):
    out=[]
    for x in PR['snap']:
        for idx,role in [(x['i'],'main'),(x['twin'],'twin')]:
            if idx is None: continue
            r=S.iloc[idx]
            if r.match==m: out.append(dict(key=int(r.snap_frame),team=int(r.team),per=int(r.period),press=None,ghost=('link' if x['lens']=='L1' and role=='main' else None)))
    for x in PR['ep']:
        for idx,role in [(x['i'],'main'),(x['twin'],'twin')]:
            if idx is None: continue
            r=E.iloc[idx]
            if r.match==m: out.append(dict(key=int(r.frame1),team=int(r.team_id),per=int(r.period),press=[int(p) for p in r.press_ids.split(',')],ghost=('beyond' if role=='main' else None)))
    for x in PR['l4']:
        if x['match']==m: out.append(dict(key=x['f'],team=x['team_id'],per=x['period'],press=None,ghost=None))
    U={}
    for c in out:
        cid=f"{m}_{c['key']}_{c['team']}"
        if cid not in U or (c['ghost'] and not U[cid]['ghost']): U[cid]=c
    return U
def run(m):
    d=pd.read_csv(f'{BASE}/{m}/{m}_dynamic_events.csv',low_memory=False)
    meta=json.load(open(f'{BASE}/{m}/{m}_match.json')); team={p['id']:p['team_id'] for p in meta['players']}
    gk={p['id'] for p in meta['players'] if p['player_role']['acronym']=='GK'}
    home=meta['home_team']['id']; hs=meta['home_team_side']
    FR=load_tracking(m); pos=d[d.event_type=='player_possession'].sort_values('frame_start')
    pv=pos[['frame_start','frame_end','player_id','event_id']].values
    og=d[d.event_type=='passing_option'].groupby('associated_player_possession_event_id')
    roster={int(p['id']):[p['team_id'],p['number'],p['short_name']] for p in meta['players']}
    ps={p['period']:p['start_frame'] for p in meta['match_periods']}
    clips={}
    for cid,c in clips_for(m).items():
        tm=c['team']; s=1 if ((tm==home)==(hs[c['per']-1]=='left_to_right')) else -1; press=c['press'] or []
        frames=[]; gh=None; kinfo=None
        for f in range(c['key']-15,c['key']+76,2):
            if f not in FR: continue
            P,_,ball=FR[f]
            fr=dict(f=f,p=[[k,int(round(v[0]*s*10)),int(round(v[1]*s*10))] for k,v in P.items()])
            if ball: fr['ba']=[int(round(ball[0]*s*10)),int(round(ball[1]*s*10))]
            cur=pv[(pv[:,0]<=f)&(pv[:,1]>=f)]
            L=[s*P[k][0] for k in press if k in P]; Lm=max(L) if L else None
            if len(cur):
                car=int(cur[0,2]); eid=cur[0,3]
                if car in P and team.get(car)==tm:
                    C=np.array(P[car]); opp=np.array([v for k,v in P.items() if team.get(k) not in (tm,None)])
                    opts=[]
                    if eid in og.groups:
                        o=og.get_group(eid); opts=[int(k) for k in o[(o.frame_start<=f)&(o.frame_end>=f)].player_id if int(k) in P and team.get(int(k))==tm]
                    op=[k for k in opts if not closed(C,np.array(P[k]),opp)]
                    fr.update(c=car,o=op,cl=[k for k in opts if k not in op],
                        l=[[a,b] for a,b in itertools.combinations(op,2) if np.linalg.norm(np.array(P[a])-np.array(P[b]))<25 and not closed(np.array(P[a]),np.array(P[b]),opp)],
                        b=[k for k in op if Lm is not None and s*P[k][0]>Lm+1])
                    if f in (c['key'],c['key']+1) and c['ghost'] and gh is None:
                        gh=ghost(c['ghost'],P,car,tm,s,team,gk,ball,op,Lm)
                elif car in P: fr.update(c=car)
            if Lm is not None: fr['L']=round(Lm,1)
            frames.append(fr)
        sec=(c['key']-ps[c['per']])/10+(45*60 if c['per']==2 else 0)
        clips[cid]=dict(fr=frames,key=c['key'],att=tm,press=press,ghost=gh,t=f"{c['per']}T {int(sec//60):02d}:{int(sec%60):02d}")
    lab=f"{meta['home_team']['short_name']} {meta['home_team_score']}-{meta['away_team_score']} {meta['away_team']['short_name']}"
    return m,dict(label=lab,roster=roster,clips=clips)
if __name__=='__main__':
    SITE=os.path.join(os.path.dirname(__file__),'..','tool','data'); os.makedirs(SITE,exist_ok=True)
    with Pool(2) as pl: out=pl.map(run,MATCHES())
    G={}
    for m,data in out:
        json.dump(data,open(f'{SITE}/{m}.json','w'),separators=(',',':'))
        for cid,c in data['clips'].items(): G[cid]=dict(t=c['t'],ghost=c['ghost'],lab=data['label'],gname=data['roster'][c['ghost']['pid']][2] if c['ghost'] else None)
    json.dump(G,open(f'{OUT}/clipmeta.json','w')); print(len(G),'clip')
