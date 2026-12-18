"""Misura reale piu' pulita: y_dif = b*x_att + c*x_palla + e*x_altri_attaccanti(media) + g*x_altri_difensori(media),
sia per il difensore piu' vicino (<8 m) sia per un placebo (difensore a >20 m dallo stesso attaccante).
Se il placebo da' un b simile, il co-movimento e' spostamento collettivo, non reazione all'attaccante."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/user/dr'); from dr_model2 import *
C = pd.read_parquet('/home/user/out_dr/contesti.parquet')
ctx = C.drop_duplicates(['match_id', 'k']).set_index(['match_id', 'k'])[['fase', 'ball_x', 'diff_def', 'def_team']]
rows = []; rng = np.random.default_rng(0)
for mid in TEST:
    d = np.load(f'/home/user/data/drs20/{mid}.npz'); X, M, typ, gk = d['X'], d['M'], d['typ'], d['gk']
    for k in range(0, len(X), 2):
        if (mid, k) not in ctx.index: continue
        xs = X[k]; v = xs[:, ANC] - xs[:, ANC - 1]; dev = xs[:, T0] - (xs[:, ANC] + v * A)
        ok = M[k, :, ANC] & M[k, :, T0] & (np.abs(dev) < 5).all(1)
        de = [j for j in range(11, 22) if typ[k, j] == 1 and ok[j]]; at = [j for j in range(11) if typ[k, j] == 0 and not gk[k, j] and ok[j]]
        if len(de) < 5 or len(at) < 5: continue
        for a in rng.permutation(at)[:3]:
            dist = np.linalg.norm(xs[de, ANC] - xs[a, ANC], axis=1)
            far = [de[i] for i in np.where(dist > 20)[0]]
            for tipo, j in [('vicino', de[dist.argmin()] if dist.min() < 8 else None), ('placebo >20 m', far[rng.integers(len(far))] if far else None)]:
                if j is None: continue
                oa = np.mean([dev[i] for i in at if i != a], 0); od = np.mean([dev[i] for i in de if i != j], 0)
                rows.append(dict(match_id=mid, k=k, tipo=tipo, xa=dev[a], xd=dev[j], xb=dev[22], oa=oa, od=od))
R = pd.DataFrame(rows).join(ctx, on=['match_id', 'k'])
R['zona'] = pd.cut(R.ball_x, [-60, -17.5, 17.5, 60], labels=['loro difesa', 'centrocampo', 'vicino alla nostra porta'])
def b(g, full=True):
    Y = np.concatenate(g.xd.values); cols = ['xa', 'xb'] + (['oa', 'od'] if full else [])
    Xm = np.stack([np.concatenate(g[c].values) for c in cols], 1)
    return np.linalg.lstsq(Xm, Y, rcond=None)[0][0]
out = []
for tipo, g in R.groupby('tipo'):
    out.append(dict(contesto='tutti', valore='', tipo=tipo, n=len(g), b_solo_palla=b(g, False), b_pulito=b(g)))
    for col in ['zona', 'fase']:
        for v, h in g.groupby(col, observed=True):
            if len(h) > 1000: out.append(dict(contesto=col, valore=v, tipo=tipo, n=len(h), b_solo_palla=b(h, False), b_pulito=b(h)))
T = pd.DataFrame(out); T.to_csv('/home/user/out_dr/reale_pulito.csv', index=False); print(T.round(3).to_string())
