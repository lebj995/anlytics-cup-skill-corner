"""Fantasma con difensori reattivi.
Per ogni episodio organizzato delle partite di TEST (mai viste in addestramento) riprendo lo spostamento migliore
del controfattuale originale (tm_cf: un compagno spostato di r = 1..5 m) e confronto:
  - difensori fermi (come tm_cf)
  - difensori reattivi: sposto tutta la storia (1 s) del compagno di (dx,dy), faccio prevedere al modello le traiettorie
    con e senza fantasma; la reazione di ogni difensore = previsione(fantasma) - previsione(reale) a tau secondi.
    Le posizioni dei difensori diventano posizione attuale + reazione (velocita' invariate).
Poi ricalcolo opzioni sicure / motif / P(uscita) con la stessa funzione del progetto.
Uso: python3 -I dr_ghost.py <out.parquet>"""
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/user/dr'); sys.path.insert(0, '/home/user/code')
import os; os.environ['DR_H'] = '20'
from dr_model3 import *; from dr_samples import build
from tm_build import motifs, lane_safety, SAFE
from statsmodels.iolib.smpickle import load_pickle
torch.set_num_threads(4)
M = load_pickle('/home/user/out_tm/modello_uscita.pkl')
NAME, UF = sys.argv[3], bool(int(sys.argv[4])); net = Net3(UF)
if NAME == 'v2': net.load_v2(sys.argv[2])
else: net.load_state_dict(torch.load(sys.argv[2]))
net.eval()
D = pd.read_parquet('/home/user/out_tm/episodi_organizzati.parquet')
TAUS = {0.0: A - 1, 1.0: A + 9}   # indici nell'uscita (passo 0 = ancora+0,1 s): t e t+1 s
MODE = 'rampa'
rows = []; chk = []
for mid in TEST:
    E = D[D.match_id == mid]; CF = pd.read_parquet(f'/mnt/project-files/trova-momenti/dati/controfattuale/{mid}.parquet')
    POS = pd.read_parquet(f'/home/user/data/tm/{mid}_pos.parquet')
    import json; home = json.load(open(f'/home/user/data/raw/{mid}/{mid}_match.json'))['home_team']['id']
    S = build(f'/home/user/data/dr/{mid}.npz', frames=list(E.frame.astype(int)), att=[0 if t == home else 1 for t in E.team_id])
    ph = pd.read_csv(f'/home/user/data/raw/{mid}/{mid}_phases_of_play.csv')
    def fase_of(f, team):
        p = ph[(ph.frame_start <= f) & (ph.frame_end >= f) & (ph.team_in_possession_id == team)]
        return FASI.index(p.team_out_of_possession_phase_type.iloc[0]) if len(p) and p.team_out_of_possession_phase_type.iloc[0] in FASI else 0
    for k, (_, e) in enumerate(E.iterrows()):
        if S['X'][k] is None: continue
        X = torch.from_numpy(S['X'][k]); typ = torch.from_numpy(S['typ'][k]); gk = torch.from_numpy(S['gk'][k]); pid = S['pid'][k]
        p = POS[(POS.ep_id == e.ep_id) & (POS.off == e.off)].reset_index(drop=True)
        if not len(p) or p.carrier.sum() != 1: continue
        slot = {int(q): i for i, q in enumerate(pid) if typ[i] < 2}
        if any(int(q) not in slot for q in p.player_id): continue
        # controllo orientamento: le posizioni del progetto e le mie devono coincidere
        sl = [slot[int(q)] for q in p.player_id]
        err = np.abs(X[sl, T0].numpy() - p[['x', 'y']].values).max(); chk.append(err)
        if err > 0.5: continue
        P = p[['x', 'y']].values; V = p[['vx', 'vy']].values; att = p.att.values; gkm = p.gk.values
        ci = int(np.where(p.carrier)[0][0]); pidx = list(np.where(p.presser)[0]); dmask = ~att
        base = dict(nd=min(e.n_direct, 3), abp100=e.area2_beyond_press / 100, tri_pc=float(e.tri_pc), rombo=float(e.rombo),
                    pressure=e.pressure, x=e.x, ay=abs(e.y), n_opp10=e.n_opp10, d_near=e.d_near)
        p0 = float(M.predict(pd.DataFrame([base]))[0])
        cfe = CF[CF.ep_id == e.ep_id]
        if not len(cfe): continue
        Xb = [X]; meta = []
        for _, c in cfe.iterrows():
            j = int(np.where(p.player_id == c.player)[0][0]); s = slot[int(c.player)]
            Xg = X.clone(); dd = torch.tensor([c.dx, c.dy], dtype=torch.float32)
            if MODE == 'rampa': Xg[s, ANC + 1:T0 + 1] += torch.linspace(0.1, 1, A)[:, None] * dd   # corsa diversa nell'ultimo secondo
            else: Xg[s, :T0 + 1] += dd                                                              # 'sempre li'' da 2 s
            Xb.append(Xg); meta.append((c, j))
        with torch.no_grad():
            pr = net(torch.stack(Xb), typ.expand(len(Xb), -1), gk.expand(len(Xb), -1), torch.full((len(Xb),), fase_of(int(e.frame), e.team_id))).numpy()
        dslots = [slot[int(q)] for q in p.player_id[dmask]]
        for b, (c, j) in enumerate(meta, 1):
            Q = P.copy(); Q[j] += (c.dx, c.dy); u = np.array([c.dx, c.dy]) / c.r
            dist = np.linalg.norm(P[dmask] - Q[j], axis=1); near = dist.argmin()
            # ricalcolo sia "fermi" (verifica: deve ridare p_new di tm_cf) sia "reattivi"
            out = dict(match_id=mid, ep_id=e.ep_id, esito=e.esito, phase=e.phase, r=c.r, p0=p0, p_cf=c.p_new, player=int(c.player),
                       psafe_ghost0=float(lane_safety(P[ci], P[j][None], P[dmask], V[dmask])[0]))
            for name, tau in [('fermi', None)] + [(f'r{t}', i) for t, i in TAUS.items()]:
                Dd = np.zeros((dmask.sum(), 2)) if tau is None else pr[b][dslots, tau] - pr[0][dslots, tau]
                if MODE == 'regola' and tau is not None:   # limite alto empirico: il marcatore entro 8 m segue il 36% (t) dello spostamento
                    d0 = np.linalg.norm(P[dmask] - P[j], axis=1); Dd = np.zeros((dmask.sum(), 2))
                    if d0.min() < 8: Dd[d0.argmin()] = 0.36 * np.array([c.dx, c.dy])
                dP = P[dmask] + Dd
                if name == 'r1.0': Dsave = Dd
                m = motifs(Q[ci], Q, V, att, ci, gkm, dP, V[dmask], pidx, [], with_area=False)
                f = dict(base, nd=min(m['n_direct'], 3), tri_pc=float(m['tri_pc']), rombo=float(m['rombo']))
                out[f'p_{name}'] = float(M.predict(pd.DataFrame([f]))[0]); out[f'nd_{name}'] = m['n_direct']; out[f'motif_{name}'] = m['motif']
                out[f'psafe_ghost_{name}'] = float(lane_safety(Q[ci], Q[j][None], dP, V[dmask])[0])
                if tau is not None:
                    mag = np.linalg.norm(Dd, axis=1)
                    out[f'near_mag_{name}'] = mag[near]; out[f'near_par_{name}'] = Dd[near] @ u   # componente lungo lo spostamento del fantasma
                    out[f'sum_mag_{name}'] = mag.sum(); out[f'far_mag_{name}'] = mag[dist > 20].mean() if (dist > 20).any() else np.nan
                    rad = ((Q[j] - P[dmask]) / np.maximum(dist, 1e-6)[:, None] * Dd).sum(1)   # componente verso il fantasma
                    out[f'near_toward_{name}'] = rad[near]; out[f'close_toward_{name}'] = rad[dist < 10].mean() if (dist < 10).any() else np.nan
            out['near_dist'] = dist[near]; out['dist_list'] = dist.tolist(); out['dd_list'] = Dsave.ravel().tolist(); rows.append(out)
    print(mid, len(rows), 'orientamento: errore max', np.max(chk), 'scartati', int((np.array(chk) > 0.5).sum()), 'di', len(chk), flush=True)
pd.DataFrame(rows).to_parquet(sys.argv[1])
