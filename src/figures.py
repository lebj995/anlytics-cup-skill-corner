"""Step 7. Figures 1 and 2 of the README."""
import os, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import OUT
FIG=os.path.join(os.path.dirname(__file__),'..','figures'); os.makedirs(FIG,exist_ok=True)
D=pd.read_parquet(f'{OUT}/motifs.parquet'); N=len(D); pr=D.p>=1
c=lambda k,e: int(((D.k_open==k)&D.edges_open.isin(e)).sum()); cp=lambda k,e: int(((D.k_open==k)&D.edges_open.isin(e)&pr).sum())
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
rows=[('2 free options',[('Fan',2,[],c(2,[0]),cp(2,[0]),False,'main result: −5.6 pp ball lost'),('Triangle',2,[(0,1)],c(2,[1]),cp(2,[1]),True,'')]),
      ('3 free options',[('Fan',3,[],c(3,[0]),cp(3,[0]),False,''),('One link',3,[(0,1)],c(3,[1]),cp(3,[1]),False,''),('Chain',3,[(0,1),(1,2)],c(3,[2]),cp(3,[2]),True,''),('Full diamond',3,[(0,1),(1,2),(0,2)],c(3,[3]),cp(3,[3]),True,'')]),
      ('4 free options',[('Few links (0–3)',4,[(0,1),(2,3)],c(4,[0, 1, 2, 3]),cp(4,[0, 1, 2, 3]),False,''),('Many links (4–6)',4,[(0,1),(1,2),(2,3),(0,2),(1,3)],c(4,[4, 5, 6]),cp(4,[4, 5, 6]),True,'')])]
fig=plt.figure(figsize=(12,8.2),dpi=160); fig.patch.set_facecolor('white')
W=0.205; H=0.2; x0=0.16; ys=[0.68,0.38,0.08]
mx=max(c[3] for _,r in rows for c in r)
for (rt,cells),y in zip(rows,ys):
    fig.text(0.015,y+H*0.62,rt,fontsize=12,fontweight='bold',color='#191919')
    for j,(nm,k,L,n,npr,con,note) in enumerate(cells):
        ax=fig.add_axes([x0+j*W,y+0.055,W-0.02,H-0.02]); ax.set_xlim(-1.35,1.35); ax.set_ylim(-0.35,1.25); ax.axis('off')
        ax.add_patch(FancyBboxPatch((-1.32,-0.32),2.64,1.54,boxstyle='round,pad=0,rounding_size=0.08',fc='#1f6b45',ec='none'))
        ang=np.linspace(150,30,k) if k>1 else [90]; O=[(0.95*np.cos(np.radians(a)),0.15+0.85*np.sin(np.radians(a))) for a in ang]
        for o in O: ax.plot([0,o[0]],[0,o[1]],color='white',lw=2)
        for a,b in L: ax.plot([O[a][0],O[b][0]],[O[a][1],O[b][1]],color='#ffd84a',lw=3)
        for o in O: ax.add_patch(Circle(o,0.1,color='#2f80ff',zorder=3))
        ax.add_patch(Circle((0,0),0.1,color='#2f80ff',zorder=3)); ax.add_patch(Circle((0,0),0.16,fill=False,ec='#ffd84a',lw=2,zorder=4))
        if con: ax.text(1.25,1.12,'connected',ha='right',va='top',fontsize=8,color='#121614',bbox=dict(boxstyle='round,pad=0.25',fc='#ffd84a',ec='none'))
        fig.text(x0+j*W,y+0.035,nm,fontsize=10.5,fontweight='bold',color='#191919')
        bx=fig.add_axes([x0+j*W,y+0.0,W-0.02,0.022]); bx.barh([0],[n/mx],color='#257de0',height=1); bx.set_xlim(0,1); bx.axis('off')
        fig.text(x0+j*W,y-0.022,f"{100*n/N:.1f}% of possessions · {npr:,} under pressure",fontsize=8.5,color='#555555')
fig.text(0.015,0.965,'The motifs: shapes of the free passing options at the moment with most options',fontsize=13,fontweight='bold',color='#191919')
fig.text(0.015,0.935,f'White: free lane from the carrier (ringed); yellow: link between two options. "Connected" = more than half of the possible links. Bars: share of all {N:,} possessions.',fontsize=9,color='#555555')
fig.text(0.6,0.205,'Not shown: 0–1 free option (35.4%), 5+ options (0.5%).\nA fan with 3 or 4 options is rare (1.4% and <0.1%):\nmost multi-option possessions have at least one link.',fontsize=9,color='#555555',va='top')
fig1=fig; fig.savefig(f'{FIG}/fig1_motifs.png',facecolor='white')


# ---- Figure 2
D=os.path.join(os.path.dirname(__file__),'..','tool','data')+'/'; FIG=os.path.join(os.path.dirname(__file__),'..','figures'); I=json.load(open(D+'index.json'))
it=[i for i in I['items'] if i['L']=='L1' and i['loss'] and i.get('tw') and i.get('ghost') and i['tw_loss']==0 and i.get('sim')=='alta' and i['p']>=2]
def load(c):
    m=c.split('_')[0]; d=json.load(open(D+m+'.json')); x=d['clips'][c]; x['R']=d['roster']; return x
def oppof(x,f):
    R=x['R']; return np.array([(a/10,b/10) for k,a,b in f['p'] if R.get(str(k)) and R[str(k)][0]!=x['att']])
def closed(A,B,opp):
    A=np.array(A);B=np.array(B);u=B-A;L=u@u;t=((opp-A)@u)/L;d=np.linalg.norm(opp-(A+np.outer(t,u)),axis=1);return bool(((t>0.05)&(t<0.95)&(d<1.5)).any())
def keyframe(x):
    for f in x['fr']:
        if f['f']>=x['key'] and f.get('o') is not None and len(f.get('o',[]))>=2: return f
    return min(x['fr'],key=lambda f:abs(f['f']-x['key']))
def draw(ax,x,title,sub,ghost):
    ax.add_patch(Rectangle((-52.5,-34),105,68,color='#1f6b45'))
    for a in [dict(xy=(-52.5,-34),w=105,h=68),dict(xy=(-52.5,-20.15),w=16.5,h=40.3),dict(xy=(36,-20.15),w=16.5,h=40.3)]:
        ax.add_patch(Rectangle(a['xy'],a['w'],a['h'],fill=False,ec='white',lw=1,alpha=.6))
    ax.plot([0,0],[-34,34],color='white',lw=1,alpha=.6); ax.add_patch(Circle((0,0),9.15,fill=False,ec='white',lw=1,alpha=.6))
    f=keyframe(x); P={int(k):(a/10,b/10) for k,a,b in f['p']}; R=x['R']; c=f.get('c')
    for k in f.get('cl',[]): ax.plot(*zip(P[c],P[k]),color='white',lw=1,ls=':',alpha=.6)
    for k in f.get('o',[]): ax.plot(*zip(P[c],P[k]),color='white',lw=2.2)
    for a,b in f.get('l',[]): ax.plot(*zip(P[a],P[b]),color='#ffd84a',lw=3)
    g=x['ghost']
    if ghost and g:
        ax.annotate('',xy=g['to'],xytext=P[g['pid']],arrowprops=dict(arrowstyle='->',color='white',lw=1.8,ls='--'))
        ax.add_patch(Circle(g['to'],1.3,fill=False,ec='white',ls='--',lw=1.5)); opp=oppof(x,f)
        ax.plot(*zip(P[c],g['to']),color='white',lw=1.6,ls='--')
        for o in f.get('o',[]):
            if o!=g['pid'] and np.linalg.norm(np.array(P[o])-np.array(g['to']))<25 and not closed(P[o],g['to'],opp): ax.plot(*zip(P[o],g['to']),color='#ffd84a',lw=2.5,ls='--')
        ax.text(g['to'][0]+1.8,g['to'][1]+1.5,f"ghost +{g['d']} m",color='white',fontsize=9,fontweight='bold')
    for k,(px,py) in P.items():
        r=R.get(str(k)); home=r and r[0]==x['att']
        ax.add_patch(Circle((px,py),0.9,color='#2f80ff' if home else '#f2f2f2',zorder=3))
        if k==c: ax.add_patch(Circle((px,py),1.4,fill=False,ec='#ffd84a',lw=2.2,zorder=4))
    if f.get('ba'): ax.add_patch(Circle((f['ba'][0]/10,f['ba'][1]/10),0.7,color='white',ec='#121614',zorder=5))
    pts=[P[c]]+[P[k] for k in f.get('o',[]) if k in P]+([g['to'],P[g['pid']]] if ghost and g and g['pid'] in P else [])
    pts=np.array(pts); x0,y0=pts.min(0)-6; x1,y1=pts.max(0)+6; w=max(x1-x0,(y1-y0)*60/34,50); h=w*34/60; mx,my=(x0+x1)/2,(y0+y1)/2
    ax.set_xlim(mx-w/2,mx+w/2); ax.set_ylim(my-h/2,my+h/2); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(title,loc='left',fontsize=11,fontweight='bold',color='#191919'); ax.text(0,-0.04,sub,transform=ax.transAxes,va='top',fontsize=9.5,color='#191919')
i=[x for x in I['items'] if x['L']=='L1' and x['c']=='1959846_33642_868'][0]; best=(i,load(i['c']),load(i['tw']))
i,a,b=best
fig,ax=plt.subplots(1,2,figsize=(12,5.8),dpi=160)
draw(ax[0],a,f"Fan under pressure – {i['team']}, {i['t']}",f"Medium pressure · {i['v']['o']} opponent{'s' if i['v']['o']!=1 else ''} within 10 m · nearest {i['v']['dn']} m · xPass {i['v']['xp']}\nOptions not linked → ball lost",True)
draw(ax[1],b,f"Matched twin: triangle – {i['tw_team']}, {i['tw_t']}",f"Medium pressure · {i['tv']['o']} opponent{'s' if i['tv']['o']!=1 else ''} within 10 m · nearest {i['tv']['dn']} m · xPass {i['tv']['xp']}\nOptions linked (yellow) → ball kept",False)
fig.text(0.01,0.005,'Team in possession in blue, attacking left→right; carrier ringed in yellow. White: free lane (no opponent within 1.5 m); dotted: closed option. Ghost: smallest teammate move (≤5 m, never offside) creating\na free lane (dashed white) and a link (dashed yellow).',fontsize=8,color='#666666')
plt.subplots_adjust(left=0.01,right=0.99,top=0.9,bottom=0.17,wspace=0.04); fig.savefig(f'{FIG}/fig2_tool.png',facecolor='white'); print(i['c'],i['tw'],i['lab'],i['tw_lab'])
