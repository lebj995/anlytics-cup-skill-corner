"""Errore del modello ancorato sui difensori delle 5 partite di test: in t (1 s dopo l'ultima posizione vista)
e a t+1, t+2, t+3 s. Baseline: difensore fermo all'ancora; velocita' costante dall'ancora."""
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/user/dr'); from dr_model2 import *
torch.set_num_threads(4)
net = Net2(); net.load_state_dict(torch.load(sys.argv[2])); net.eval()
te = load(TEST); P = []
with torch.no_grad():
    for i in range(0, len(te['X']), 1024): P.append(net(te['X'][i:i+1024], te['typ'][i:i+1024], te['gk'][i:i+1024]))
tgt, m = target(te['X'], te['M']); m = m.numpy()
preds = {'fermo all\'ancora': torch.zeros_like(tgt), 'vel. costante': cv_def(te['X']), 'modello ancorato': torch.cat(P)}
rows = []
for name, p in preds.items():
    e = (p - tgt).norm(dim=-1).numpy()
    for lab, k in [('t (1 s senza vederli)', A - 1), ('t+1 s', A + 9), ('t+2 s', A + 19), ('t+3 s', A + 29)]:
        rows.append(dict(modello=name, istante=lab, errore_m=(e[..., k] * m[..., k]).sum() / m[..., k].sum(),
                         p90=np.percentile(e[..., k][m[..., k]], 90)))
R = pd.DataFrame(rows); R.to_csv(sys.argv[1], index=False)
print(R.pivot_table(index='istante', columns='modello', values='errore_m', sort=False).round(2).to_string())
