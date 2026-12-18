"""La reazione dei difensori cambia col contesto? Confronto dati reali vs modello ancorato (5 partite di test).
Coppie: attaccante (non portiere) e difensore piu' vicino entro 8 m all'ancora (t-1 s).
REALE: deviazione dalla velocita' costante in 1 s; y_dif = b*x_att + c*x_palla (minimi quadrati sui vettori):
       b = quanto il difensore segue la deviazione dell'attaccante, tolto l'effetto comune della palla.
MODELLO: sposto l'attaccante di 3 m a rampa nell'ultimo secondo, direzione casuale; reazione del difensore
       lungo la direzione / 3 m = coefficiente del modello (in t, stessa finestra del reale, e a t+1 s)."""
import sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/user/dr'); from dr_model2 import *
torch.manual_seed(1); torch.set_num_threads(4); rng = np.random.default_rng(1)
net = Net2(); net.load_state_dict(torch.load('/home/user/data/dr_net2.pt')); net.eval()
rows = []
for mid in TEST:
    d = np.load(f'/home/user/data/drs20/{mid}.npz'); raw = np.load(f'/home/user/data/dr/{mid}.npz')
    meta = json.load(open(f'/home/user/data/raw/{mid}/{mid}_match.json')); home = meta['home_team']['id']; away = meta['away_team']['id']
    ph = pd.read_csv(f'/home/user/data/raw/{mid}/{mid}_phases_of_play.csv')
    goals = ph[ph.team_possession_lead_to_goal == True][['frame_end', 'team_in_possession_id']].values
    fr_pos = {f: i for i, f in enumerate(raw['frame'])}
    X, M, typ, gk, frames = d['X'], d['M'], d['typ'], d['gk'], d['frame']
    sel = np.arange(0, len(X), 2)
    for k0 in range(0, len(sel), 128):
        ks = sel[k0:k0 + 128]; batch = []; info = []
        for k in ks:
            f = int(frames[k]); i = fr_pos[f]
            att_team = raw['poss'][i]  # 0 casa, 1 trasferta (gia' riempito in avanti)
            att_id = home if att_team == 0 else away; def_id = away if att_team == 0 else home
            p = ph[(ph.frame_start <= f) & (ph.frame_end >= f)]
            fase = p.team_out_of_possession_phase_type.iloc[0] if len(p) else 'nessuna'
            g_def = sum(1 for fe, t in goals if fe < f and t == def_id); g_att = sum(1 for fe, t in goals if fe < f and t == att_id)
            xs = X[k]; v = xs[:, ANC] - xs[:, ANC - 1]; dev = xs[:, T0] - (xs[:, ANC] + v * A)
            de = [j for j in range(11, 22) if typ[k, j] == 1 and M[k, j, ANC] and M[k, j, T0]]
            at = [j for j in range(11) if typ[k, j] == 0 and not gk[k, j] and M[k, j, ANC] and M[k, j, T0]]
            if not de or not M[k, 22, T0]: continue
            cand = []
            for a in at:
                dist = np.linalg.norm(xs[de, ANC] - xs[a, ANC], axis=1)
                if dist.min() < 8: cand.append((a, de[dist.argmin()], dist.min()))
            for a, j, dd in [cand[c] for c in rng.permutation(len(cand))[:3]]:
                ang = rng.uniform(0, 2 * np.pi); u = np.array([np.cos(ang), np.sin(ang)], np.float32)
                Xg = xs.copy(); Xg[a, ANC + 1:T0 + 1] += np.linspace(0.1, 1, A)[:, None] * 3 * u
                batch += [xs, Xg]
                info.append(dict(match_id=mid, def_team=def_id, k=k, a=a, j=j, dist=dd, ux=u[0], uy=u[1], fase=fase, diff_def=g_def - g_att,
                                 ball_x=xs[22, T0, 0], att_x=xs[a, T0, 0], d_ball=np.linalg.norm(xs[a, T0] - xs[22, T0]),
                                 xa=dev[a, 0], ya=dev[a, 1], xd=dev[j, 0], yd=dev[j, 1], xb=dev[22, 0], yb=dev[22, 1]))
        if not batch: continue
        Xb = torch.from_numpy(np.stack(batch)); n = len(info)
        tb = torch.from_numpy(np.repeat(typ[[r['k'] for r in info]], 2, 0)); gb = torch.from_numpy(np.repeat(gk[[r['k'] for r in info]], 2, 0))
        with torch.no_grad(): pr = net(Xb, tb, gb).numpy()
        for q, r in enumerate(info):
            u = np.array([r['ux'], r['uy']]); D = pr[2 * q + 1, r['j']] - pr[2 * q, r['j']]
            r['m_t'] = D[A - 1] @ u / 3; r['m_t1'] = D[A + 9] @ u / 3; rows.append(r)
    print(mid, len(rows), flush=True)
pd.DataFrame(rows).to_parquet(sys.argv[1])
