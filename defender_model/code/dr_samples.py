"""Costruisce i campioni per il modello: in ogni istante t (ogni STRIDE frame) 22 giocatori + palla,
H=10 frame di storia (1 s, t incluso) e F=30 frame di futuro (3 s), orientati in modo che la squadra in possesso
attacchi verso +x (stessa convenzione di tm_build: si moltiplicano x e y per il verso).
Slot 0-10 = squadra in possesso, 11-21 = squadra che difende, 22 = palla."""
import numpy as np
import os
H, F = int(os.environ.get('DR_H', 10)), 30; L = H + F

def build(npz, frames=None, stride=5, att=None):
    d = np.load(npz); P, B, per, poss, fr = d['P'], d['B'], d['per'], d['poss'], d['frame']
    team, gk, ids, hd = d['team'], d['gk'], d['ids'], d['home_dir']
    T = len(fr)
    if frames is None:
        cand = np.arange(H - 1, T - F, stride)
    else:
        pos = {f: i for i, f in enumerate(fr)}; cand = np.array([pos.get(f, -1) for f in frames])
    out = dict(X=[], M=[], typ=[], gk=[], pid=[], frame=[], ok=[])
    for n, t in enumerate(cand):
        good = t >= H - 1 and t + F < T and poss[t] >= 0 if t >= 0 else False
        if good:
            sl = slice(t - H + 1, t + F + 1)
            good = (fr[sl][-1] - fr[sl][0] == L - 1) and (per[sl] == per[t]).all()
        if not good:
            if frames is not None:
                for k in out: out[k].append(None)
            continue
        a = poss[t] if att is None else att[n]; flip = hd[t] if a == 0 else -hd[t]
        X = np.full((23, L, 2), np.nan, np.float32); typ = np.full(23, 3, np.int8); g = np.zeros(23, bool); pid = np.zeros(23, np.int64)
        here = ~np.isnan(P[t, :, 0])
        for side, base in ((a, 0), (1 - a, 11)):
            js = np.where(here & (team == side))[0][:11]
            X[base:base + len(js)] = P[sl, js].transpose(1, 0, 2) * flip
            typ[base:base + len(js)] = 0 if base == 0 else 1; g[base:base + len(js)] = gk[js]; pid[base:base + len(js)] = ids[js]
        X[22] = B[sl] * flip; typ[22] = 2
        M = ~np.isnan(X[..., 0]); M[typ == 3] = False
        out['X'].append(np.nan_to_num(X)); out['M'].append(M); out['typ'].append(typ); out['gk'].append(g)
        out['pid'].append(pid); out['frame'].append(fr[t]); out['ok'].append(True)
    if frames is not None: return out
    return {k: np.stack(v) for k, v in out.items()}

if __name__ == '__main__':
    import sys, glob, os
    OUT = '/home/user/data/drs' if H == 10 else f'/home/user/data/drs{H}'; os.makedirs(OUT, exist_ok=True)
    for f in sorted(glob.glob('/home/user/data/dr/*.npz')):
        S = build(f); mid = os.path.basename(f)[:-4]
        np.savez(f'{OUT}/{mid}.npz', **{k: v for k, v in S.items() if k != 'ok'})
        print(mid, S['X'].shape, flush=True)
