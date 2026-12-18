"""Confronto varianti sulle 5 partite di test: errore difensori, reazione del marcatore per fase vs reale.
Uso: dr_eval3.py <out.csv> nome:percorso:usa_fase ..."""
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/user/dr'); from dr_model3 import *
torch.set_num_threads(4)
te = load3(TEST); tgt, m = target(te['X'], te['M'])
R = pd.read_csv('/home/user/out_dr/reale_pulito.csv'); R = R[(R.tipo == 'vicino') & (R.contesto == 'fase')].set_index('valore').b_pulito
rows = []
for spec in sys.argv[2:]:
    name, path, uf = spec.split(':'); net = Net3(bool(int(uf)))
    if name == 'v2': net.load_v2(path)
    else: net.load_state_dict(torch.load(path))
    net.eval(); P = []; CT = []; CT1 = []; OK = []; g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for i in range(0, len(te['X']), 1024):
            sl = slice(i, i + 1024); args = (te['X'][sl], te['typ'][sl], te['gk'][sl], te['fase'][sl])
            p = net(*args); P.append(p)
            c_t, c_t1, ok = reazione(net, *args, amp=1.0, gen=g, base=p); CT.append(c_t); CT1.append(c_t1); OK.append(ok)
    e = (torch.cat(P) - tgt).norm(dim=-1).numpy(); mm = m.numpy()
    r = dict(modello=name)
    for lab, k in [('err_t', A - 1), ('err_t+1', A + 9), ('err_t+3', A + 29)]: r[lab] = (e[..., k] * mm[..., k]).sum() / mm[..., k].sum()
    ct, ct1, ok, fa = torch.cat(CT).numpy(), torch.cat(CT1).numpy(), torch.cat(OK).numpy(), te['fase'].numpy()
    r['reaz_t'] = ct[ok].mean(); r['reaz_t+1'] = ct1[ok].mean()
    per = {}
    for i, f in enumerate(FASI):
        s = ok & (fa == i)
        if s.sum() > 300: per[f] = ct[s].mean(); r[f'reaz_t_{f}'] = per[f]
    com = [f for f in per if f in R.index]
    r['corr_fasi_vs_reale'] = np.corrcoef([per[f] for f in com], [R[f] for f in com])[0, 1]
    r['n_fasi'] = len(com); rows.append(r); print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
T = pd.DataFrame(rows); T.to_csv(sys.argv[1], index=False)
