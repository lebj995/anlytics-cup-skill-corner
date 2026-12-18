"""Il modello riproduce il co-movimento reale? Stessa regressione di dr_reale_pulito (difensore piu' vicino <8 m,
controlli palla + media altri attaccanti + media altri difensori), ma con la deviazione del difensore PREVISTA
dal modello (in t) al posto di quella vera. Se b_previsto ~ b_reale, il modello ha imparato il co-movimento
osservato; la reazione piccola all'intervento (fantasma) vuol dire che lo attribuisce ad altri segnali."""
import sys, numpy as np, torch
sys.path.insert(0, '/home/user/dr'); from dr_model3 import *
torch.set_num_threads(4); te = load3(TEST); rng = np.random.default_rng(0)
for spec in sys.argv[1:]:
    name, path, uf = spec.split(':'); net = Net3(bool(int(uf)))
    net.load_v2(path) if name == 'v2' else net.load_state_dict(torch.load(path)); net.eval()
    Yr, Yp, Xs = [], [], []
    with torch.no_grad():
        for i in range(0, len(te['X']), 2048):
            sl = slice(i, i + 2048); X = te['X'][sl]; pr = net(X, te['typ'][sl], te['gk'][sl], te['fase'][sl]).numpy(); Xn = X.numpy()
            M, typ, gk = te['M'][sl].numpy(), te['typ'][sl].numpy(), te['gk'][sl].numpy()
            for k in range(0, len(Xn), 2):
                xs = Xn[k]; v = xs[:, ANC] - xs[:, ANC - 1]; cvt = xs[:, ANC] + v * A; dev = xs[:, T0] - cvt
                pdev = xs[:, ANC] + pr[k, :, A - 1] - cvt
                ok = M[k, :, ANC] & M[k, :, T0] & (np.abs(dev) < 5).all(1)
                de = [j for j in range(11, 22) if typ[k, j] == 1 and ok[j]]; at = [j for j in range(11) if typ[k, j] == 0 and not gk[k, j] and ok[j]]
                if len(de) < 5 or len(at) < 5 or not ok[22]: continue
                a = rng.choice(at); dist = np.linalg.norm(xs[de, ANC] - xs[a, ANC], axis=1)
                if dist.min() >= 8: continue
                j = de[dist.argmin()]
                Yr.append(dev[j]); Yp.append(pdev[j])
                Xs.append(np.stack([dev[a], dev[22], np.mean([dev[q] for q in at if q != a], 0), np.mean([dev[q] for q in de if q != j], 0)], 1))
    Xm = np.concatenate(Xs); br = np.linalg.lstsq(Xm, np.concatenate(Yr), rcond=None)[0][0]; bp = np.linalg.lstsq(Xm, np.concatenate(Yp), rcond=None)[0][0]
    # senza il controllo 'altri difensori' (che il modello non vede in t: usa solo attaccanti e palla)
    bp2 = np.linalg.lstsq(Xm[:, :3], np.concatenate(Yp), rcond=None)[0][0]; br2 = np.linalg.lstsq(Xm[:, :3], np.concatenate(Yr), rcond=None)[0][0]
    print(name, 'n', len(Yr), 'b reale', round(br, 3), 'b previsto', round(bp, 3), '| senza controllo altri difensori: reale', round(br2, 3), 'previsto', round(bp2, 3), flush=True)
