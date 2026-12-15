"""Step 1. One snapshot per possession (frame with most active SkillCorner passing options),
free lanes, links and shapes under every lane rule. Output: outputs/motifs.parquet"""
import json, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
from common import *

def shape(C, P, opts, opp, rule, vel):
    if rule.startswith('d'):
        thr = float(rule[1:]); cl = lambda a, b, va=None: closed(a, b, opp, thr)
    else:
        t, v, bf = map(float, rule[1:].split('_')); cl = lambda a, b: closed_phys(a, b, opp, vel, t, v, bf)
    op = [k for k in opts if not cl(C, np.array(P[k]))]
    lk = [(a, b) for a, b in itertools.combinations(op, 2)
          if np.linalg.norm(np.array(P[a]) - np.array(P[b])) < 25 and not cl(np.array(P[a]), np.array(P[b]))]
    return op, lk

def run(m):
    d = pd.read_csv(f'{DATA}/{m}/{m}_dynamic_events.csv', low_memory=False)
    team = {p['id']: p['team_id'] for p in json.load(open(f'{DATA}/{m}/{m}_match.json'))['players']}
    pos = d[d.event_type == 'player_possession'].sort_values('frame_start').reset_index(drop=True)
    og = d[d.event_type == 'passing_option'].groupby('associated_player_possession_event_id')
    snaps = {}
    for e in pos.itertuples():
        if e.event_id not in og.groups: continue
        o = og.get_group(e.event_id); fs = np.arange(int(e.frame_start), int(e.frame_end) + 1)
        if len(fs) == 0: continue
        cnt = ((o.frame_start.values[:, None] <= fs) & (o.frame_end.values[:, None] >= fs)).sum(0)
        if cnt.max() == 0: continue
        f = int(fs[cnt.argmax()]); act = o[(o.frame_start <= f) & (o.frame_end >= f)]
        snaps[e.event_id] = (f, dict(zip(act.player_id.astype(int), act.xpass_completion)))
    need = {v[0] for v in snaps.values()} | {v[0] - 2 for v in snaps.values()}
    FR = load_tracking(m, need)
    starts = pos[['frame_start', 'team_id']].values; rows = []
    for e in pos.itertuples():
        if e.event_id not in snaps: continue
        f, opts = snaps[e.event_id]
        if f not in FR or e.player_id not in FR[f][0]: continue
        P = FR[f][0]; Pm = FR.get(f - 2, FR[f])[0]; tm = e.team_id; C = np.array(P[e.player_id])
        ok = [k for k, v in P.items() if team.get(k) not in (tm, None)]
        if not ok: continue
        opp = np.array([P[k] for k in ok]); vel = np.array([(np.array(P[k]) - np.array(Pm.get(k, P[k]))) / 0.2 for k in ok])
        ids = [k for k in opts if k in P and team.get(k) == tm]
        dn = np.linalg.norm(opp - C, axis=1); nxt = starts[(starts[:, 0] > f) & (starts[:, 1] != tm)]
        r = dict(match=m, event_id=e.event_id, team=tm, carrier=int(e.player_id), period=int(e.period), snap_frame=f,
                 opp10=int((dn < 10).sum()), d_nearest_opp=dn.min(), x_start=e.x_start, y_start=e.y_start,
                 p=PMAP.get(e.overall_pressure_start, np.nan), phase=e.team_in_possession_phase_type,
                 loss=int(e.end_type == 'possession_loss' or e.pass_outcome in ('unsuccessful', 'offside')),
                 opp_poss_5s=int(len(nxt) > 0 and nxt[:, 0].min() - f <= 50), lb=int(pd.notna(e.furthest_line_break)),
                 fwd=float(e.pass_direction == 'forward') if pd.notna(e.pass_direction) else np.nan,
                 bypassed=e.n_opponents_bypassed)
        for rule in RULES:
            op, lk = shape(C, P, ids, opp, rule, vel); s = '' if rule == 'd1.5' else '_' + rule
            r['k_open' + s] = len(op); r['edges_open' + s] = len(lk)
            r['xpass_open' + s] = np.nanmean([opts[k] for k in op]) if op else np.nan
            r['d_car_open' + s] = np.mean([np.linalg.norm(np.array(P[k]) - C) for k in op]) if op else np.nan
            if rule == 'd1.5': r['open_ids'] = ','.join(map(str, op)); r['links'] = ';'.join(f'{a}-{b}' for a, b in lk)
        rows.append(r)
    return rows

if __name__ == '__main__':
    with Pool(2) as pl: out = pl.map(run, MATCHES())
    D = pd.DataFrame([r for o in out for r in o]); D.to_parquet(f'{OUT}/motifs.parquet'); print(len(D), 'snapshots')
