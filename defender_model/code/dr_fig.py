"""Figura: (A) esempio di fantasma con difensori reattivi; (B) guadagno medio di P(uscita) per spostamenti di 3 m
nei 4 scenari. Uso: python3 -I dr_fig.py <ep_id> <out.png>"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ep = sys.argv[1]; mid = int(ep.split('_')[0])
G = pd.read_parquet('/home/user/out_dr/ghost_rampa.parquet'); R = pd.read_parquet('/home/user/out_dr/ghost_regola.parquet')
row = G[(G.ep_id == ep) & (G.r == 3)].iloc[0]
E = pd.read_parquet('/home/user/out_tm/episodi_organizzati.parquet').set_index('ep_id').loc[ep]
POS = pd.read_parquet(f'/home/user/data/tm/{mid}_pos.parquet'); p = POS[(POS.ep_id == ep) & (POS.off == E.off)].reset_index(drop=True)
CF = pd.read_parquet(f'/mnt/project-files/trova-momenti/dati/controfattuale/{mid}.parquet'); c = CF[(CF.ep_id == ep) & (CF.r == 3)].iloc[0]
BLU, ORA, AQ, INK, GR = '#257de0', '#f47230', '#00b894', '#222222', '#8a8a8a'
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.45, 1]))
a.add_patch(Rectangle((-52.5, -34), 105, 68, fill=False, ec=GR, lw=1)); a.axvline(0, color=GR, lw=0.8)
att = p.att.values; P = p[['x', 'y']].values; j = int(np.where(p.player_id == c.player)[0][0])
Dd = np.array(row.dd_list).reshape(-1, 2); dP = P[~att]
a.scatter(*P[att & ~p.carrier.values].T, s=70, c=BLU, ec='white', lw=1.5, zorder=3, label='squadra in possesso')
a.scatter(*P[p.carrier.values].T, s=110, c=BLU, ec=INK, lw=2, zorder=4, label='portatore')
a.scatter(*dP.T, s=70, facecolors='white', edgecolors=ORA, lw=2, zorder=3, label='difensori reali')
Q = P[j] + (c.dx, c.dy)
a.annotate('', Q, P[j], arrowprops=dict(arrowstyle='->', color=AQ, lw=2.5))
a.scatter(*Q, s=90, c=AQ, ec='white', lw=1.5, zorder=5, label='fantasma (+3 m)')
big = np.linalg.norm(Dd, axis=1) > 0.1
for k in np.where(big)[0]: a.annotate('', dP[k] + Dd[k], dP[k], arrowprops=dict(arrowstyle='->', color=ORA, lw=2))
a.scatter(*(dP + Dd)[big].T, s=70, c=ORA, ec='white', lw=1.5, zorder=4, label='difensori dopo la reazione (modello, +1 s)')
a.axvline(E.xline, color=ORA, ls=':', lw=1); a.text(E.xline + 0.5, 32, 'linea di pressione', color=INK, fontsize=8)
o = P[p.carrier.values][0]; a.plot([o[0], Q[0]], [o[1], Q[1]], color=AQ, lw=1, ls='--')
xs = np.r_[P[:, 0], Q[0]]; ys = np.r_[P[:, 1], Q[1]]
a.set_xlim(max(-52.5, xs.min() - 4), min(52.5, max(xs.max() + 4, xs.min() + 50))); a.set_ylim(-35, 35); a.set_aspect('equal')
a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
a.set_title(f'A. {E.partita if "partita" in E else mid}, {E.tempo}\nP(uscita): reale {row.p0:.0%}, fantasma con difensori fermi {row.p_fermi:.0%}, con difensori reattivi {row["p_r1.0"]:.0%}', fontsize=10, loc='left', color=INK)
a.legend(loc='lower left', fontsize=7.5, frameon=False, ncol=2)
g3, r3 = G[G.r == 3], R[R.r == 3]
vals = [('difensori fermi\n(controfattuale attuale)', (g3.p_fermi - g3.p0).mean()), ('modello, reazione in t', (g3['p_r0.0'] - g3.p0).mean()),
        ('modello, reazione a t+1 s', (g3['p_r1.0'] - g3.p0).mean()), ('regola empirica: marcatore\nsegue il 36% (limite alto)', (r3['p_r0.0'] - r3.p0).mean())]
y = np.arange(len(vals))[::-1]
b.barh(y, [v * 100 for _, v in vals], color=[GR, ORA, ORA, ORA], height=0.55)
for yy, (lab, v) in zip(y, vals): b.text(v * 100 + 0.1, yy, f'+{v*100:.1f}', va='center', fontsize=10, color=INK)
b.set_yticks(y); b.set_yticklabels([l for l, _ in vals], fontsize=9); b.set_xlabel('guadagno medio di P(uscita pulita), punti percentuali')
b.set_xlim(0, 7.5); [b.spines[s].set_visible(False) for s in ['top', 'right']]
b.set_title(f'B. Spostamento di 3 m, {g3.ep_id.nunique()} episodi di 5 partite mai viste dal modello', fontsize=10, loc='left', color=INK)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=150); print('ok')
