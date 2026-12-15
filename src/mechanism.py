"""Step 4. Mechanism: when A receives with a free A-B lane, does A pass on to B?
Output: outputs/mechanism.parquet and printed estimates"""
import json, os, numpy as np, pandas as pd, itertools, sys
from multiprocessing import Pool
from episodes import load_tracking, closed, BASE, PMAP
from common import OUT, MATCHES
def run(m):
    d=pd.read_csv(f'{BASE}/{m}/{m}_dynamic_events.csv',low_memory=False)
    team={p['id']:p['team_id'] for p in json.load(open(f'{BASE}/{m}/{m}_match.json'))['players']}
    FR=load_tracking(m); pos=d[d.event_type=='player_possession'].sort_values('frame_start').reset_index(drop=True)
    og=d[d.event_type=='passing_option'].groupby('associated_player_possession_event_id'); rows=[]
    for i in range(len(pos)-2):
        e,a,nx=pos.iloc[i],pos.iloc[i+1],pos.iloc[i+2]
        if e.end_type!='pass' or e.pass_outcome!='successful' or a.team_id!=e.team_id or e.event_id not in og.groups: continue
        f=int(e.frame_end); A=int(a.player_id); car=int(e.player_id)
        if f not in FR or car not in FR[f][0] or A not in FR[f][0]: continue
        P=FR[f][0]; tm=e.team_id; C=np.array(P[car]); opp=np.array([v for k,v in P.items() if team.get(k) not in (tm,None)])
        o=og.get_group(e.event_id); o=o[(o.frame_start<=f)&(o.frame_end>=f)]
        open_=[int(k) for k in o.player_id if int(k) in P and team.get(int(k))==tm and not closed(C,np.array(P[int(k)]),opp)]
        if A not in open_: continue
        for B in open_:
            if B==A: continue
            dAB=np.linalg.norm(np.array(P[A])-np.array(P[B]))
            link=int(dAB<25 and not closed(np.array(P[A]),np.array(P[B]),opp))
            nextp=int(nx.player_id) if a.end_type=='pass' and nx.team_id==tm else None
            kind='persa' if (a.end_type=='possession_loss' or a.pass_outcome in ('unsuccessful','offside') or nx.team_id!=tm) else ('terzo uomo' if nextp==B else ('uno-due' if nextp==car else ('altro' if nextp else 'altro esito')))
            rows.append(dict(match=m,team=tm,p=PMAP.get(e.overall_pressure_start,np.nan),link=link,dAB=dAB,toB=int(nextp==B),kind=kind,pid=e.event_id))
    return rows
if __name__=='__main__':
    with Pool(2) as pl: out=pl.map(run,MATCHES())
    M=pd.DataFrame([r for o in out for r in o]); M.to_parquet(f'{OUT}/mechanism.parquet')
    import statsmodels.formula.api as smf
    M=M.dropna(subset=['p']); M['pr']=(M.p>=1).astype(int)
    for lab,Z in [('tutti',M),('pressione bassa',M[M.pr==0]),('pressione media+alta',M[M.pr==1])]:
        r=smf.ols('toB ~ link + dAB + I(dAB**2) + C(p) + C(team)',Z).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(Z.match)[0]})
        print(f'{lab:22s} coppie A-B {len(Z):5d} | A passa a B: collegato {Z[Z.link==1].toB.mean()*100:.1f}% vs chiuso {Z[Z.link==0].toB.mean()*100:.1f}% | aggiustato {r.params.link*100:+.1f} (±{1.96*r.bse.link*100:.1f})')
