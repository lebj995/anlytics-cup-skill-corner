"""ADE/FDE sulle 5 partite di test (mai viste in addestramento).
ADE = errore medio di posizione lungo l'orizzonte; FDE = errore all'ultimo istante dell'orizzonte. In metri.
Confronto: fermo (nessun movimento), velocita' costante, modello. Anche solo negli istanti degli episodi di pressione."""
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/user/dr'); from dr_model import *
torch.set_num_threads(4)
net = Net(); net.load_state_dict(torch.load(sys.argv[2])); net.eval()
te = load(TEST)
D = pd.read_parquet('/home/user/out_tm/episodi_organizzati.parquet')
I = pd.concat([pd.read_parquet(f'/home/user/data/tm/{m}_ist.parquet').assign(match_id=m) for m in TEST])
press = set(zip(I.match_id, I.frame))
inpress = np.array([(int(m), int(f)) in press or any((int(m), int(f) + d) in press for d in (-2, -1, 1, 2)) for m, f in zip(te['mid'], te['frame'])])
preds = {'fermo': [], 'vel. costante': [], 'modello': []}
with torch.no_grad():
    for i in range(0, len(te['X']), 1024):
        X = te['X'][i:i+1024]
        preds['fermo'].append(torch.zeros_like(cv_pred(X))); preds['vel. costante'].append(cv_pred(X))
        preds['modello'].append(net(X, te['typ'][i:i+1024], te['gk'][i:i+1024]))
X = te['X']; tgt = X[..., H:, :] - X[..., H - 1:H, :]; m = (te['M'][..., H:] & te['M'][..., H - 1:H]).numpy()
grp = {'attaccanti': slice(0, 11), 'difensori': slice(11, 22), 'palla': slice(22, 23)}
rows = []
for name, p in preds.items():
    e = (torch.cat(p) - tgt).norm(dim=-1).numpy()
    for sub, sel in [('tutti gli istanti', np.ones(len(e), bool)), ('episodi di pressione', inpress)]:
        for g, s in grp.items():
            for hz, k in [(1, 10), (2, 20), (3, 30)]:
                ee, mm = e[sel, s, :k], m[sel, s, :k]
                rows.append(dict(sottoinsieme=sub, gruppo=g, modello=name, orizzonte_s=hz,
                                 ADE=(ee * mm).sum() / mm.sum(), FDE=(ee[..., -1] * mm[..., -1]).sum() / mm[..., -1].sum(), n=int(sel.sum())))
R = pd.DataFrame(rows); R.to_csv(sys.argv[1], index=False)
print(R[R.orizzonte_s.isin([1, 3])].pivot_table(index=['sottoinsieme', 'gruppo', 'orizzonte_s'], columns='modello', values=['ADE', 'FDE']).round(2).to_string())
