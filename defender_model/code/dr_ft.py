"""Fine-tuning dal modello ancorato v2. Uso: dr_ft.py <nome> <usa_fase 0/1> <lambda_penalita'> [epoche]
Penalita' (variante 2): per ogni fase presente nel lotto, (media del coefficiente di inseguimento del modello in t
 - coefficiente reale pulito di quella fase, stimato sulle partite di addestramento)^2, pesata per la quota della fase."""
import sys, time, glob, os, json, torch
sys.path.insert(0, '/home/user/dr'); from dr_model3 import *
name, use_fase, lam = sys.argv[1], bool(int(sys.argv[2])), float(sys.argv[3]); EP = int(sys.argv[4]) if len(sys.argv) > 4 else 3
torch.manual_seed(0); torch.set_num_threads(4); g = torch.Generator().manual_seed(0)
breal = json.load(open('/home/user/data/fasi/b_reale_train.json')); BT = torch.tensor([breal[f] for f in FASI])
ALL = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob('/home/user/data/drs20/*.npz'))
tr, va = load3([m for m in ALL if m not in TEST + VAL]), load3(VAL)
net = Net3(use_fase); net.load_v2('/home/user/data/dr_net2.pt')
BS, NP = 256, 64
opt = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=1e-4)
steps = EP * (len(tr['X']) // BS); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-4, total_steps=steps, pct_start=0.1)
def lossf(pred, X, M):
    tgt, m = target(X, M); return ((pred - tgt).norm(dim=-1) * m).sum() / m.sum()
def evaluate(d, n=20000):
    net.eval(); s = c = 0
    with torch.no_grad():
        for i in range(0, min(n, len(d['X'])), 1024):
            s += lossf(net(d['X'][i:i+1024], d['typ'][i:i+1024], d['gk'][i:i+1024], d['fase'][i:i+1024]), d['X'][i:i+1024], d['M'][i:i+1024]).item(); c += 1
    net.train(); return s / c
print(name, 'val iniziale', round(evaluate(va), 4), flush=True)
t0 = time.time(); best = 99
for ep in range(EP):
    perm = torch.randperm(len(tr['X']))
    for it in range(len(tr['X']) // BS):
        b = perm[it*BS:(it+1)*BS]; X = tr['X'][b].clone()
        if torch.rand(1) < 0.5: X[..., 1] = -X[..., 1]
        typ, gk, fa = tr['typ'][b], tr['gk'][b], tr['fase'][b]
        pred = net(X, typ, gk, fa); loss = lossf(pred, X, tr['M'][b]); pen = torch.tensor(0.)
        if lam > 0:
            c_t, _, ok = reazione(net, X[:NP], typ[:NP], gk[:NP], fa[:NP], 1.0, g, base=pred[:NP])
            for f in fa[:NP][ok].unique():
                s = ok & (fa[:NP] == f); pen = pen + s.sum() / ok.sum() * (c_t[s].mean() - BT[f]) ** 2
        tot = loss + lam * pen
        opt.zero_grad(); tot.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if it % 200 == 0: print(f'ep {ep} it {it} loss {loss.item():.3f} pen {pen.item():.4f} t {time.time()-t0:.0f}s', flush=True)
    v = evaluate(va); print(f'== ep {ep} val {v:.4f} t {time.time()-t0:.0f}s', flush=True)
    if v < best or lam > 0: best = min(best, v); torch.save(net.state_dict(), f'/home/user/data/ft_{name}.pt')   # con penalita' tengo l'ultima epoca
print('FINE', best)
