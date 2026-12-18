"""Modello 'ancorato' per i difensori (stile ghosting).
Attaccanti e palla: visti fino all'istante t (1 s di storia). Difensori: visti solo fino a t - 1 s (ancora).
Il modello deve dedurre dove sono i difensori in t (e nei 3 s dopo) dai movimenti di attaccanti e palla
nell'ultimo secondo: e' questo che lo obbliga a imparare come i difensori reagiscono agli attaccanti.
Campioni con H=20 (2 s di storia): indice 19 = t, indice 9 = ancora dei difensori."""
import torch, torch.nn as nn, numpy as np
H, F, A = 20, 30, 10
T0 = H - 1; ANC = T0 - A          # 19, 9
NOUT = A + F                      # 40 passi: da t-0,9 s a t+3 s
TEST = [1959846, 1996435, 2006363, 2013725, 2015213]; VAL = [1874553, 2017461]

def last_known(X, typ):
    """per ogni gettone: indice dell'ultimo istante visto (t per attaccanti/palla, t-1 s per difensori)"""
    d = (typ == 1)[..., None, None]
    cur = torch.where(d, X[..., ANC, :][..., None, :], X[..., T0, :][..., None, :])[..., 0, :]
    hist = torch.where(d, X[..., ANC - 9:ANC, :], X[..., T0 - 9:T0, :])
    prev = torch.where(d[..., 0, :], X[..., ANC - 1, :], X[..., T0 - 1, :])
    return cur, hist, prev

def cv_def(X):  # velocita' costante dall'ancora, per i difensori
    v = X[..., ANC, :] - X[..., ANC - 1, :]
    k = torch.arange(1, NOUT + 1, dtype=X.dtype)
    return v[..., None, :] * k[:, None]

def feats(X, typ, gk):
    cur, hist, prev = last_known(X, typ)
    ball = X[..., 22:23, T0, :]
    oh = torch.nn.functional.one_hot(typ.clamp(max=2).long(), 3).float()
    return torch.cat([cur / torch.tensor([52.5, 34.0]), ((hist - cur[..., None, :]) / 5.0).flatten(-2), (cur - prev) * 10 / 8.0,
                      (cur - ball) / 20.0, oh, gk[..., None].float()], -1)

class Net2(nn.Module):
    def __init__(s, d=128, L=4):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(28, d), nn.GELU(), nn.Linear(d, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 2 * d, 0.0, batch_first=True, norm_first=True), L, enable_nested_tensor=False)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, NOUT * 2))
    def forward(s, X, typ, gk):
        """spostamenti dei difensori rispetto all'ancora, per i 40 passi dopo l'ancora: (...,23,40,2) (solo slot 11-21 hanno senso)"""
        h = s.enc(s.inp(feats(X, typ, gk)), src_key_padding_mask=(typ == 3))
        return cv_def(X) + s.out(h).view(*X.shape[:-3], 23, NOUT, 2)

def target(X, M):
    tgt = X[..., ANC + 1:, :] - X[..., ANC:ANC + 1, :]
    m = M[..., ANC + 1:] & M[..., ANC:ANC + 1]
    m = m.clone(); m[..., :11, :] = False; m[..., 22, :] = False
    return tgt, m

def load(mids):
    D = [np.load(f'/home/user/data/drs20/{m}.npz') for m in mids]
    return {k: torch.from_numpy(np.concatenate([d[k] for d in D])) for k in ['X', 'M', 'typ', 'gk', 'frame']} | \
           {'mid': torch.from_numpy(np.concatenate([np.full(len(d['frame']), m) for d, m in zip(D, mids)]))}
