"""Step 5. Effects in pressure episodes: free options beyond the pressure line and triangle (LPM, team FE, clustered by match)."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
from common import OUT
E=pd.read_parquet(f'{OUT}/episodes.parquet'); E['org']=E.phase.isin(['build_up','create'])
E['pulita']=(E.esito=='uscita pulita').astype(int); E['persa']=(E.esito=='persa').astype(int)
E['oltre1']=(E.n_beyond>0).astype(int); E['nb']=E.n_beyond.clip(0,3); E['ay']=E.y.abs()
F='C(p) + x + I(x**2) + ay + opp10 + d_nearest + k_open + C(team)'
def fit(o,v,Z):
    m=smf.ols(f'{o} ~ {v} + {F}',Z).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(Z.match)[0]})
    return f'{m.params[v]*100:+5.1f} (±{1.96*m.bse[v]*100:.1f}){"*" if m.pvalues[v]<.05 else " "}'
for lab,Z in [('ORGANIZZATI',E[E.org]),('TUTTI',E)]:
    print(f'\n== {lab} ({len(Z)})          uscita pulita     palla persa')
    for v,l in [('nb','opzioni oltre la pressione (ognuna)'),('oltre1','almeno un\'opzione oltre'),('triangolo','triangolo (≥1 collegamento)')]:
        print(f'  {l:38s} {fit("pulita",v,Z)}   {fit("persa",v,Z)}')
Z=E[E.org]
print('\nuso dell\'opzione oltre (organizzati): c\'è nel',round(Z.oltre1.mean()*100),'% degli episodi')
