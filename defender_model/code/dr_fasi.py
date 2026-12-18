"""Etichetta di fase (dal punto di vista della squadra che difende) per ogni campione drs20, e coefficiente reale
'pulito' di inseguimento del marcatore per fase sulle partite di ADDESTRAMENTO (per la penalita' della variante 2).
Fase = team_out_of_possession_phase_type della fase di gioco SkillCorner che contiene il frame, se la squadra
in possesso coincide con quella del campione; altrimenti 'nessuna' (gioco fermo, possesso conteso)."""
import sys, json, glob, os, numpy as np, pandas as pd
sys.path.insert(0, '/home/user/dr'); from dr_model2 import *
FASI = ['nessuna', 'high_block', 'medium_block', 'low_block', 'chaotic', 'defending_direct', 'defending_set_play', 'defending_transition', 'defending_quick_break']
os.makedirs('/home/user/data/fasi', exist_ok=True)
ALL = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob('/home/user/data/drs20/*.npz'))
rows = []; rng = np.random.default_rng(0)
for mid in ALL:
    d = np.load(f'/home/user/data/drs20/{mid}.npz'); raw = np.load(f'/home/user/data/dr/{mid}.npz')
    meta = json.load(open(f'/home/user/data/raw/{mid}/{mid}_match.json')); home, away = meta['home_team']['id'], meta['away_team']['id']
    ph = pd.read_csv(f'/home/user/data/raw/{mid}/{mid}_phases_of_play.csv').sort_values('frame_start')
    fr_pos = {f: i for i, f in enumerate(raw['frame'])}
    fs, fe, tip, top = ph.frame_start.values, ph.frame_end.values, ph.team_in_possession_id.values, ph.team_out_of_possession_phase_type.values
    lab = np.zeros(len(d['frame']), np.int8)
    for k, f in enumerate(d['frame']):
        att = home if raw['poss'][fr_pos[int(f)]] == 0 else away
        i = np.searchsorted(fs, f, side='right') - 1
        if i >= 0 and fe[i] >= f and tip[i] == att and top[i] in FASI: lab[k] = FASI.index(top[i])
    np.save(f'/home/user/data/fasi/{mid}.npy', lab)
    if mid in TEST + VAL: continue
    X, M, typ, gk = d['X'], d['M'], d['typ'], d['gk']
    for k in range(0, len(X), 2):
        xs = X[k]; v = xs[:, ANC] - xs[:, ANC - 1]; dev = xs[:, T0] - (xs[:, ANC] + v * A)
        ok = M[k, :, ANC] & M[k, :, T0] & (np.abs(dev) < 5).all(1)
        de = [j for j in range(11, 22) if typ[k, j] == 1 and ok[j]]; at = [j for j in range(11) if typ[k, j] == 0 and not gk[k, j] and ok[j]]
        if len(de) < 5 or len(at) < 5 or not ok[22]: continue
        for a in rng.permutation(at)[:3]:
            dist = np.linalg.norm(xs[de, ANC] - xs[a, ANC], axis=1)
            if dist.min() >= 8: continue
            j = de[dist.argmin()]
            rows.append((lab[k], dev[a], dev[j], dev[22], np.mean([dev[i] for i in at if i != a], 0), np.mean([dev[i] for i in de if i != j], 0)))
    print(mid, np.bincount(lab, minlength=len(FASI)), flush=True)
def b(rs):
    Y = np.concatenate([r[2] for r in rs]); Xm = np.stack([np.concatenate([r[c] for r in rs]) for c in (1, 3, 4, 5)], 1)
    return np.linalg.lstsq(Xm, Y, rcond=None)[0][0]
out = {'tutte': b(rows)}
for i, f in enumerate(FASI):
    rs = [r for r in rows if r[0] == i]
    out[f] = b(rs) if len(rs) > 500 else out['tutte']
    print(f, len(rs), round(out[f], 3))
json.dump({k: float(v) for k, v in out.items()}, open('/home/user/data/fasi/b_reale_train.json', 'w'), indent=1)
