"""Modello multi-agente: transformer sui 23 'gettoni' (22 giocatori + palla). Ogni gettone guarda tutti gli altri
(self-attention), quindi la previsione di un difensore dipende da dove sono attaccanti, compagni e palla.
Previsione = velocita' costante + correzione appresa (residuo), per 30 frame (3 s)."""
import torch, torch.nn as nn, numpy as np
H, F = 10, 30
TEST = [1959846, 1996435, 2006363, 2013725, 2015213]; VAL = [1874553, 2017461]
CVK = 1  # velocita costante dall ultimo frame (scelta sulla partita 1874553: ADE 3 s 1,42 m contro 1,58 con 0,4 s)

def cv_pred(X):  # X: (...,23,40,2) -> (...,23,F,2) spostamenti rispetto a t
    v = (X[..., H - 1, :] - X[..., H - 1 - CVK, :]) / CVK
    k = torch.arange(1, F + 1, dtype=X.dtype, device=X.device)
    return v[..., None, :] * k[:, None]

def feats(X, typ, gk):
    cur = X[..., H - 1, :]
    hist = (X[..., :H - 1, :] - cur[..., None, :]) / 5.0
    vel = (X[..., H - 1, :] - X[..., H - 2, :]) * 10 / 8.0
    ball = cur[..., 22:23, :]
    oh = torch.nn.functional.one_hot(typ.clamp(max=2).long(), 3).float()
    return torch.cat([cur / torch.tensor([52.5, 34.0]), hist.flatten(-2), vel, (cur - ball) / 20.0, oh, gk[..., None].float()], -1)

class Net(nn.Module):
    def __init__(s, d=128, L=4):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(2 + 18 + 2 + 2 + 3 + 1, d), nn.GELU(), nn.Linear(d, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 2 * d, 0.0, batch_first=True, norm_first=True), L)
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, F * 2))
    def forward(s, X, typ, gk):
        h = s.enc(s.inp(feats(X, typ, gk)), src_key_padding_mask=(typ == 3))
        return cv_pred(X) + s.out(h).view(*X.shape[:-3], 23, F, 2)

def load(mids):
    D = [np.load(f'/home/user/data/drs/{m}.npz') for m in mids]
    return {k: torch.from_numpy(np.concatenate([d[k] for d in D])) for k in ['X', 'M', 'typ', 'gk', 'frame']} | \
           {'mid': torch.from_numpy(np.concatenate([np.full(len(d['frame']), m) for d, m in zip(D, mids)]))}
