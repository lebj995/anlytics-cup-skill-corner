import sys, numpy as np, pandas as pd
R = pd.read_parquet('/home/user/out_dr/contesti.parquet')
R = R[(R[['xa', 'ya', 'xd', 'yd']].abs() < 5).all(1)]   # tolgo i salti del tracking (es. 142 m in 1 s)
R['zona'] = pd.cut(R.ball_x, [-60, -17.5, 17.5, 60], labels=['palla nella loro difesa', 'palla a centrocampo', 'palla vicino alla nostra porta'])
R['vicino_palla'] = np.where(R.d_ball < 15, 'attaccante <15 m dalla palla', 'attaccante lontano dalla palla')
R['punteggio'] = np.select([R.diff_def > 0, R.diff_def < 0], ['difesa in vantaggio', 'difesa in svantaggio'], 'pari')
def coef(g):
    Y = np.r_[g.xd, g.yd]; Xm = np.c_[np.r_[g.xa, g.ya], np.r_[g.xb, g.yb]]
    b = np.linalg.lstsq(Xm, Y, rcond=None)[0][0]
    # errore standard per bootstrap a blocchi sulle partite sarebbe meglio; qui bootstrap semplice sugli istanti
    bs = []
    ks = g.k.astype(str) + '_' + g.match_id.astype(str); u = ks.unique(); rng = np.random.default_rng(0)
    idx = {kk: np.where(ks.values == kk)[0] for kk in u}
    for _ in range(100):
        s = np.concatenate([idx[kk] for kk in rng.choice(u, len(u))]); h = g.iloc[s]
        bs.append(np.linalg.lstsq(np.c_[np.r_[h.xa, h.ya], np.r_[h.xb, h.yb]], np.r_[h.xd, h.yd], rcond=None)[0][0])
    return pd.Series(dict(n=len(g), reale=b, reale_se=np.std(bs), modello_t=g.m_t.mean(), modello_t1=g.m_t1.mean()))
out = []
for col in ['zona', 'fase', 'vicino_palla', 'punteggio']:
    for v, g in R.groupby(col, observed=True):
        if len(g) > 1500: out.append(coef(g).rename((col, v)))
for v, g in R.groupby('def_team'): out.append(coef(g).rename(('squadra che difende', v)))
T = pd.DataFrame(out); T.index.names = ['contesto', 'valore']; T.to_csv('/home/user/out_dr/contesti_coefficienti.csv')
print(T.round(3).to_string())
sq = T.loc['squadra che difende']; print('corr squadre reale vs modello_t1', np.corrcoef(sq.reale, sq.modello_t1)[0, 1].round(2), 'n', len(sq))
nt = T.drop('squadra che difende', level=0); print('corr contesti', np.corrcoef(nt.reale, nt.modello_t1)[0, 1].round(2), np.corrcoef(nt.reale, nt.modello_t)[0, 1].round(2))
