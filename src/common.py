"""Shared helpers: paths, pressure levels, lane rules."""
import os, json, numpy as np
DATA = os.environ.get('SC_DATA', os.path.join(os.path.dirname(__file__), '..', 'data', 'opendata', 'data', 'matches'))
OUT = os.environ.get('SC_OUT', os.path.join(os.path.dirname(__file__), '..', 'outputs'))
os.makedirs(OUT, exist_ok=True)
PMAP = {'no_pressure': 0, 'low_pressure': 0, 'medium_pressure': 1, 'high_pressure': 2, 'very_high_pressure': 3}
MATCHES = lambda: sorted(m for m in os.listdir(DATA) if m.isdigit())

def closed(A, B, opp, thr=1.5):
    """Lane A->B is closed if an opponent is within thr metres of its central part (5%-95%)."""
    u = B - A; L = u @ u
    if L == 0 or len(opp) == 0: return False
    t = ((opp - A) @ u) / L
    d = np.linalg.norm(opp - (A + np.outer(t, u)), axis=1)
    return bool(((t > 0.05) & (t < 0.95) & (d < thr)).any())

# physical "average defender" rule: ball speed by pass length (median of successful passes in the data)
MIDS = np.array([5.5, 10.5, 15.5, 21.5, 30, 42.5])
VMED = np.array([6.8, 9.0, 10.6, 11.9, 13.0, 14.5])
def closed_phys(A, B, opp, vel, tau, vmax, ballf=1.0, reach=1.0):
    D = np.linalg.norm(B - A)
    if D < 2.5 or len(opp) == 0: return False
    s = np.arange(1.0, D - 1.0 + 1e-9, 0.5); u = (B - A) / D; X = A + np.outer(s, u)
    tb = s / (ballf * np.interp(D, MIDS, VMED))
    P = opp + vel * tau
    dist = np.linalg.norm(X[None] - P[:, None], axis=2)
    td = tau + np.maximum(dist - reach, 0) / vmax
    return bool((td <= tb[None]).any())

PHYS = [(t, v, 1.0) for t in (0.2, 0.3, 0.4) for v in (6, 7, 8)] + [(0.3, 6.45, 1.0), (0.3, 6.45, 1.3)]
RULES = ['d1.5', 'd1.0', 'd2.0'] + [f'p{t}_{v}_{b}' for t, v, b in PHYS]

def load_tracking(m, keep=None, ball=False):
    fr = {}
    with open(f'{DATA}/{m}/{m}_tracking_extrapolated.jsonl') as fh:
        for l in fh:
            fi = int(l[10:l.index(',')])
            if keep is not None and fi not in keep: continue
            r = json.loads(l)
            if r['period'] is None: continue
            b = r['ball_data']
            fr[fi] = ({p['player_id']: (p['x'], p['y']) for p in r['player_data']}, r['period'],
                      (b['x'], b['y']) if b and b.get('x') is not None else None)
    return fr
