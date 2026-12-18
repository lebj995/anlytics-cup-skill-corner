"""Reaction of defenders (v2 anchored model, friend's weights) to OUR ghost in the moment finder."""
import sys, json, numpy as np, torch, os
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HERE,'code')); os.environ['DR_H']='20'
from dr_model2 import *; from dr_samples import build
torch.set_num_threads(2)
net=Net2(); net.load_state_dict(torch.load(os.path.join(HERE,'dr_net2.pt'))); net.eval()
TD=os.path.join(HERE,'..','tool','data','')
RAW=os.environ.get('SC_DATA',os.path.join(HERE,'..','data'))
NPZ=os.environ.get('DR_NPZ','dr_npz')  # per-match arrays from code/dr_parse.py; I=json.load(open(TD+'index.json'))['items']
def closed(A,B,opp,thr):
    u=B-A;L=u@u
    if L==0: return False
    t=((opp-A)@u)/L;d=np.linalg.norm(opp-(A+np.outer(t,u)),axis=1);return bool(((t>0.05)&(t<0.95)&(d<thr)).any())
out={}; cache={}
items=[i for i in I if i['L'] in('L1','L2') and i.get('ghost')]
bym={}
for i in items: bym.setdefault(i['m'],[]).append(i)
for m,its in bym.items():
    D=json.load(open(TD+m+'.json')); home=json.load(open(os.path.join(RAW,m,f'{m}_match.json')))['home_team']['id']
    clips=[D['clips'][i['c']] for i in its]
    S=build(os.path.join(NPZ,f'{m}.npz'),frames=[c['key']+1 for c in clips],att=[0 if c['att']==home else 1 for c in clips])
    for k,(i,c) in enumerate(zip(its,clips)):
        if S['X'][k] is None: continue
        X=torch.from_numpy(S['X'][k]); typ=torch.from_numpy(S['typ'][k]); gk=torch.from_numpy(S['gk'][k]); pid=[int(q) for q in S['pid'][k]]
        g=c['ghost']; fr=[f for f in c['fr'] if f['f']==c['key']+1][0]
        if g['pid'] not in pid: continue
        s=pid.index(g['pid']); cur=X[s,T0].numpy(); P0=np.array([a/10 for a in [0]])
        pm={kk:(a/10,b/10) for kk,a,b in fr['p']}
        err=np.linalg.norm(cur-np.array(pm.get(g['pid'],cur)))
        dd=torch.tensor(np.array(g['to'])-cur,dtype=torch.float32)
        Xg=X.clone(); Xg[s,ANC+1:T0+1]+=torch.linspace(0.1,1,A)[:,None]*dd
        with torch.no_grad(): pr=net(torch.stack([X,Xg]),typ.expand(2,-1),gk.expand(2,-1)).numpy()
        dsl=[j for j in range(23) if typ[j]==1]
        R={}
        for name,tau in (('t',A-1),('t1',A+9)):
            Dd=pr[1][dsl,tau]-pr[0][dsl,tau]
            R[name]={pid[j]:[float(Dd[n,0]),float(Dd[n,1])] for n,j in enumerate(dsl)}
        # validity of OUR ghost with reacted defenders (positions at key frame + reaction at t+1 s)
        car=fr.get('c'); opts=[o for o in fr.get('o',[]) if o in pm]
        defs={kk:np.array(v) for kk,v in pm.items() if kk in R['t1']}
        T=np.array(g['to']); res={}
        for lab,dmap in (('fermi',{kk:np.zeros(2) for kk in defs}),('reattivi',{kk:np.array(R['t1'][kk]) for kk in defs})):
            opp=np.array([defs[kk]+dmap[kk] for kk in defs])
            if car not in pm or len(opp)==0: res[lab]=None; continue
            C=np.array(pm[car]); lane=not closed(C,T,opp,1.5)
            if i['L']=='L1': ok=lane and any(np.linalg.norm(np.array(pm[o])-T)<25 and not closed(np.array(pm[o]),T,opp,1.5) for o in opts if o!=g['pid'])
            else: ok=lane and fr.get('L') is not None and T[0]>fr['L']+1
            res[lab]=bool(ok); res[lab+'_mark']=float(np.linalg.norm(opp-T,axis=1).min())
        out[i['c']]=dict(L=i['L'],test=int(m) in TEST,err=float(err),react=R,**res,
                         near_shift=float(max(np.linalg.norm(v) for v in R['t1'].values())))
json.dump(out,open('reactions.json','w'))
# compact copy read by the moment finder (tool/data/react.json): reaction after 1 s, kept if >= 3 cm
json.dump({c:{'rx':{k:[round(a,2),round(b,2)] for k,(a,b) in v['react']['t1'].items() if (a*a+b*b)**.5>=0.03},'ok':bool(v['reattivi']),'test':bool(v['test'])} for c,v in out.items()},
          open(TD+'react.json','w'),separators=(',',':'))
import pandas as pd
df=pd.DataFrame([dict(c=k,L=v['L'],test=v['test'],err=v['err'],holds=v['reattivi'],fermi=v['fermi'],mark=v.get('reattivi_mark'),shift=v['near_shift']) for k,v in out.items()])
print(len(df),'orientation error max',df.err.max().round(3))
print(df.groupby(['L','test']).agg(n=('c','size'),fermi=('fermi','mean'),regge=('holds','mean'),spost_max=('shift','median')).round(2))
for c in ['1959846_33642_868','1927964_4054_867','2016236_5977_866']:
    if c in out: v=out[c]; print(c,'regge:',v['reattivi'],'marcatura dopo reazione',round(v.get('reattivi_mark',-1),1),'spost. max difensore',round(v['near_shift'],2))
