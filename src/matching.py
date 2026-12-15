"""Step 2. Matched comparison connected vs not connected (main result and robustness).
Output: outputs/results_matching.csv"""
import numpy as np, pandas as pd
from common import OUT, RULES
CONS = dict(xp=0.1, dc=5, o=2, x=15, y=15, dn=3)          # standard ("all widened") constraints
NPOS = {2: 1, 3: 3, 4: 6}

def prep(D, rule='d1.5'):
    s = '' if rule == 'd1.5' else '_' + rule
    B = ['k_open', 'edges_open', 'xpass_open', 'd_car_open']
    X = D.drop(columns=B).rename(columns={c + s: c for c in B}) if s else D.copy()
    X = X[X.k_open.isin([2, 3, 4])].dropna(subset=['p', 'xpass_open']).reset_index(drop=True)
    X['high'] = (X.edges_open / X.k_open.map(NPOS) > 0.5).astype(int)
    return X

def match(D, sel, seed, c=CONS):
    """Greedy one-to-one matching in random order: exact pressure level and k, tolerances on the rest."""
    T = np.where(sel & (D.high == 1))[0]; C = np.where(sel & (D.high == 0))[0]
    T = np.random.default_rng(seed).permutation(T); used = np.zeros(len(C), bool); P = []
    cols = [('opp10', c['o']), ('x_start', c['x']), ('y_start', c['y']), ('d_nearest_opp', c['dn']),
            ('xpass_open', c['xp']), ('d_car_open', c['dc'])]
    a = {k: D[k].values.astype(float) for k in ['p', 'k_open'] + [k for k, _ in cols]}; cv = {k: v[C] for k, v in a.items()}
    for t in T:
        m = (~used) & (cv['p'] == a['p'][t]) & (cv['k_open'] == a['k_open'][t]); dist = np.zeros(len(C))
        for k, tol in cols:
            dd = np.abs(cv[k] - a[k][t]); m &= dd <= tol; dist += (dd / max(tol, .5)) ** 2
        if not m.any(): continue
        dist[~m] = np.inf; j = int(np.argmin(dist)); used[j] = True; P.append((t, C[j]))
    return np.array(P)

def effect(D, sel, o, seeds=5, scale=100):
    es, lo, hi, n, sg = [], [], [], [], 0
    for s in range(seeds):
        P = match(D, sel, s); n.append(len(P))
        if len(P) < 30: continue
        dd = (D[o].values[P[:, 0]] - D[o].values[P[:, 1]]) * scale; dd = dd[~np.isnan(dd)]
        bs = dd[np.random.default_rng(100 + s).integers(0, len(dd), (1000, len(dd)))].mean(1)
        l, h = np.percentile(bs, [2.5, 97.5]); es.append(dd.mean()); lo.append(l); hi.append(h); sg += int(l > 0 or h < 0)
    if not es: return dict(est=np.nan, lo=np.nan, hi=np.nan, pairs=int(np.mean(n)), robust=False)
    return dict(est=round(np.mean(es), 2), lo=round(np.mean(lo), 2), hi=round(np.mean(hi), 2), pairs=int(np.mean(n)), robust=sg >= 4)

if __name__ == '__main__':
    D0 = pd.read_parquet(f'{OUT}/motifs.parquet'); R = []
    ORG = ['build_up', 'create', 'finish']; TR = ['transition', 'quick_break', 'chaotic', 'direct', 'disruption']
    def add(name, X, sel, outs, rule='d1.5'):
        for o in outs:
            r = effect(X, sel.values, o, scale=1 if o == 'bypassed' else 100); R.append(dict(analysis=name, rule=rule, outcome=o, **r)); print(name, rule, o, r)
    X = prep(D0); pr = X.p >= 1
    add('main: 2 options, medium/high pressure', X, pr & (X.k_open == 2), ['loss', 'opp_poss_5s', 'lb'])
    add('2 options, pressure, organised possession', X, pr & (X.k_open == 2) & X.phase.isin(ORG), ['loss', 'opp_poss_5s'])
    add('2 options, pressure, transitions/chaotic', X, pr & (X.k_open == 2) & X.phase.isin(TR), ['loss', 'opp_poss_5s'])
    add('all options, pressure', X, pr, ['loss', 'opp_poss_5s', 'lb'])
    add('3 options, pressure (2-3 vs 0-1 links)', X, pr & (X.k_open == 3), ['loss', 'lb'])
    add('low pressure, all options', X, X.p == 0, ['loss', 'lb', 'fwd', 'bypassed'])
    for rule in RULES[1:]:
        X = prep(D0, rule); pr = X.p >= 1
        add('main: 2 options, medium/high pressure', X, pr & (X.k_open == 2), ['loss'], rule)
        add('low pressure, all options', X, X.p == 0, ['lb'], rule)
    pd.DataFrame(R).to_csv(f'{OUT}/results_matching.csv', index=False)
