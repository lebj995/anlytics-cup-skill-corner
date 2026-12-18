import sys, time, glob, os, torch, numpy as np
sys.path.insert(0, '/home/user/dr'); from dr_model import *
torch.manual_seed(0); torch.set_num_threads(4)
ALL = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob('/home/user/data/drs/*.npz'))
TR = [m for m in ALL if m not in TEST + VAL]
tr, va = load(TR), load(VAL)
print('campioni train', len(tr['X']), 'val', len(va['X']), flush=True)
net = Net(); EP = int(sys.argv[1]) if len(sys.argv) > 1 else 12; BS = 256
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
steps = EP * (len(tr['X']) // BS); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
W = torch.ones(23); W[22] = 0.3
def lossf(pred, X, M):
    tgt = X[..., H:, :] - X[..., H - 1:H, :]; m = M[..., H:] & M[..., H - 1:H]
    e = (pred - tgt).norm(dim=-1) * m * W[:, None]
    return e.sum() / (m * W[:, None]).sum()
def evaluate(d, n=20000):
    net.eval(); s = 0; c = 0
    with torch.no_grad():
        for i in range(0, min(n, len(d['X'])), 1024):
            X, M = d['X'][i:i+1024], d['M'][i:i+1024]
            s += lossf(net(X, d['typ'][i:i+1024], d['gk'][i:i+1024]), X, M).item(); c += 1
    net.train(); return s / c
t0 = time.time(); best = 9
for ep in range(EP):
    perm = torch.randperm(len(tr['X']))
    for it in range(len(tr['X']) // BS):
        b = perm[it*BS:(it+1)*BS]; X = tr['X'][b].clone()
        if torch.rand(1) < 0.5: X[..., 1] = -X[..., 1]          # specchio sinistra/destra: fisicamente equivalente
        loss = lossf(net(X, tr['typ'][b], tr['gk'][b]), X, tr['M'][b])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if it % 200 == 0: print(f'ep {ep} it {it} loss {loss.item():.3f} t {time.time()-t0:.0f}s', flush=True)
    v = evaluate(va); print(f'== ep {ep} val ADE pesato {v:.3f} m  t {time.time()-t0:.0f}s', flush=True)
    if v < best: best = v; torch.save(net.state_dict(), sys.argv[2] if len(sys.argv) > 2 else '/home/user/data/dr_net.pt')
print('FINE', best)
