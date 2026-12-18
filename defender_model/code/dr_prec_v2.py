"""Precisione del modello v2 (ancorato) su addestramento / validazione / test: errore medio, mediana, p90 sui difensori
in t, t+1, t+2, t+3 s; baseline velocita' costante; dettaglio test per fase e per distanza dalla palla."""
import sys, glob, os, numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/user/dr'); from dr_model3 import *
torch.set_num_threads(4)
net = Net3(False); net.load_v2('/home/user/data/dr_net2.pt'); net.eval()
ALL = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob('/home/user/data/drs20/*.npz'))
TR = [m for m in ALL if m not in TEST + VAL]
rows = []; extra = []
for split, mids in [('addestramento (13 partite)', TR), ('validazione (2)', VAL), ('test (5, mai viste)', TEST)]:
    d = load3(mids)
    if split.startswith('addestramento'):
        idx = torch.randperm(len(d['X']), generator=torch.Generator().manual_seed(0))[:40000]; d = {k: v[idx] for k, v in d.items()}
    P = []
    with torch.no_grad():
        for i in range(0, len(d['X']), 2048): P.append(net(d['X'][i:i+2048], d['typ'][i:i+2048], d['gk'][i:i+2048], d['fase'][i:i+2048]))
    tgt, m = target(d['X'], d['M']); m = m.numpy()
    for name, p in [('modello v2', torch.cat(P)), ('vel. costante', cv_def(d['X']))]:
        e = (p - tgt).norm(dim=-1).numpy()
        for lab, k in [('t', A - 1), ('t+1 s', A + 9), ('t+2 s', A + 19), ('t+3 s', A + 29)]:
            v = e[..., k][m[..., k]]
            rows.append(dict(insieme=split, modello=name, istante=lab, media=v.mean(), mediana=np.median(v), p90=np.percentile(v, 90), n=len(v)))
        if split.startswith('test') and name == 'modello v2':
            dball = np.linalg.norm(d['X'][:, 11:22, ANC].numpy() - d['X'][:, 22:23, T0].numpy(), axis=-1)
            for k, lab in [(A - 1, 't'), (A + 9, 't+1 s')]:
                E = e[:, 11:22, k]; MM = m[:, 11:22, k]
                for i, f in enumerate(FASI):
                    s = (d['fase'].numpy() == i)[:, None] & MM
                    if s.sum() > 2000: extra.append(dict(gruppo='fase', valore=f, istante=lab, media=E[s].mean(), n=int(s.sum())))
                for lo, hi in [(0, 10), (10, 20), (20, 35), (35, 200)]:
                    s = (dball >= lo) & (dball < hi) & MM
                    extra.append(dict(gruppo='distanza dalla palla', valore=f'{lo}-{hi} m', istante=lab, media=E[s].mean(), n=int(s.sum())))
R = pd.DataFrame(rows); X = pd.DataFrame(extra)
R.to_csv('/home/user/out_dr/precisione_v2.csv', index=False); X.to_csv('/home/user/out_dr/precisione_v2_dettaglio.csv', index=False)
print(R.round(2).to_string()); print(X.round(2).to_string())
