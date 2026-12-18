"""Modello ancorato v3 = v2 + (opzionale) fase di gioco della squadra che difende come feature di ogni gettone.
Le colonne nuove del primo strato partono da zero: all'inizio del fine-tuning il modello e' identico a v2."""
import json, numpy as np, torch, torch.nn as nn
from dr_model2 import *
FASI = ['nessuna', 'high_block', 'medium_block', 'low_block', 'chaotic', 'defending_direct', 'defending_set_play', 'defending_transition', 'defending_quick_break']
NF = len(FASI)
class Net3(Net2):
    def __init__(s, use_fase):
        super().__init__(); s.use_fase = use_fase
        old = s.inp[0]; s.inp[0] = nn.Linear(28 + NF, old.out_features)
    def load_v2(s, path):
        sd = torch.load(path); w = sd['inp.0.weight']; sd['inp.0.weight'] = torch.cat([w, torch.zeros(w.shape[0], NF)], 1)
        s.load_state_dict(sd)
    def forward(s, X, typ, gk, fase):
        oh = torch.nn.functional.one_hot(fase.long(), NF).float() * float(s.use_fase)
        f = torch.cat([feats(X, typ, gk), oh[..., None, :].expand(*X.shape[:-3], 23, NF)], -1)
        h = s.enc(s.inp(f), src_key_padding_mask=(typ == 3))
        return cv_def(X) + s.out(h).view(*X.shape[:-3], 23, NOUT, 2)
def load3(mids):
    d = load(mids); d['fase'] = torch.from_numpy(np.concatenate([np.load(f'/home/user/data/fasi/{m}.npy') for m in mids])); return d

def reazione(net, X, typ, gk, fase, amp=1.0, gen=None, base=None):
    """Per ogni campione: un attaccante a caso (non portiere) con un difensore entro 8 m all'ancora; lo sposto di amp metri
    a rampa nell'ultimo secondo in direzione casuale. Restituisce il coefficiente di inseguimento del difensore piu' vicino
    in t e a t+1 s (spostamento lungo la direzione / amp) e la maschera dei campioni validi."""
    B = X.shape[0]
    Pa, Pd = X[:, :11, ANC], X[:, 11:22, ANC]
    D = torch.cdist(Pa, Pd); D = D.masked_fill((typ[:, 11:22] != 1)[:, None, :], 1e9)
    dmin, jn = D.min(-1)
    okA = (typ[:, :11] == 0) & ~gk[:, :11] & (dmin < 8)
    sc = torch.rand(B, 11, generator=gen).masked_fill(~okA, -1); a = sc.argmax(1); valid = okA.any(1)
    j = 11 + jn[torch.arange(B), a]
    ang = torch.rand(B, generator=gen) * 2 * np.pi; u = torch.stack([ang.cos(), ang.sin()], 1)
    Xg = X.clone(); ramp = torch.linspace(0.1, 1, A)
    Xg[torch.arange(B), a, ANC + 1:T0 + 1] += ramp[None, :, None] * (amp * u)[:, None, :]
    if base is None: base = net(X, typ, gk, fase)
    pg = net(Xg, typ, gk, fase)
    dd = (pg - base)[torch.arange(B), j]          # (B, NOUT, 2)
    c_t = (dd[:, A - 1] * u).sum(-1) / amp; c_t1 = (dd[:, A + 9] * u).sum(-1) / amp
    return c_t, c_t1, valid
