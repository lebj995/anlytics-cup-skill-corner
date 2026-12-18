"""Legge il tracking SkillCorner (10 Hz, extrapolated) di una partita e salva array compatti.
Uso: python3 -I dr_parse.py <cartella_partita> <out.npz>"""
import sys, json, numpy as np, orjson
mdir = sys.argv[1].rstrip('/'); mid = mdir.split('/')[-1]
meta = json.load(open(f'{mdir}/{mid}_match.json'))
home = meta['home_team']['id']
pl = [p for p in meta['players']]
ids = np.array([p['id'] for p in pl]); idx = {p: i for i, p in enumerate(ids)}
team = np.array([0 if p['team_id'] == home else 1 for p in pl])
gk = np.array([p['player_role']['acronym'] == 'GK' for p in pl])
side = meta['home_team_side']  # per periodo: lato di attacco della squadra di casa
rows = []
with open(f'{mdir}/{mid}_tracking_extrapolated.jsonl', 'rb') as fh:
    for line in fh:
        d = orjson.loads(line)
        if d['period'] is None or not d['player_data']: continue
        rows.append(d)
fr = np.array([d['frame'] for d in rows]); _, keep = np.unique(fr, return_index=True); rows = [rows[i] for i in keep]
T = len(rows); N = len(ids)
P = np.full((T, N, 2), np.nan, np.float32); B = np.full((T, 2), np.nan, np.float32)
per = np.zeros(T, np.int8); poss = np.full(T, -1, np.int8); frame = np.zeros(T, np.int32)
for t, d in enumerate(rows):
    frame[t] = d['frame']; per[t] = d['period']
    for q in d['player_data']:
        i = idx.get(q['player_id'])
        if i is not None: P[t, i] = (q['x'], q['y'])
    b = d['ball_data']
    if b and b.get('x') is not None: B[t] = (b['x'], b['y'])
    g = d['possession']['group']
    if g: poss[t] = 0 if g.startswith('home') else 1
# possesso: riempio in avanti dentro il periodo (palla contesa = ultimo possesso noto)
for t in range(1, T):
    if poss[t] < 0 and per[t] == per[t - 1]: poss[t] = poss[t - 1]
hs = np.array([1.0 if side[min(p - 1, len(side) - 1)] == 'left_to_right' else -1.0 for p in per], np.float32)
np.savez_compressed(sys.argv[2], P=P, B=B, per=per, poss=poss, frame=frame, ids=ids, team=team, gk=gk, home_dir=hs)
print(mid, T, N, np.isnan(B[:, 0]).mean().round(3), (poss < 0).mean().round(3))
