from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
d=pd.read_csv(out/'prescore.csv')
assert len(d)==460 and d.source_row.is_unique and d.switch.sum()==13 and set(d.subject)=={'Subj'+s for s in ['05','06','07','08','09','10','12']}
d['candidate']=np.where(d.switch,(d.H+d.R)/2,d.H)
d.to_csv(out/'development_midpoint_prescore.csv',index=False)
keys=['subject','source_row','run','side']
d=d.merge(pd.read_csv(out/'scored.csv',usecols=keys+['Herr','Rerr']),on=keys,validate='one_to_one')
force=d.H-d.Herr/1000
assert np.allclose(force,d.R-d.Rerr/1000,atol=1e-9,rtol=0) and len(d)==460
d['candidate_err']=(d.candidate-force)*1000
d['base_hit']=d.Herr.abs()<=1000/33+1e-9
d['candidate_hit']=d.candidate_err.abs()<=1000/33+1e-9
d['ae_base']=d.Herr.abs()
d['ae_candidate']=d.candidate_err.abs()
d['gain']=d.candidate_hit&~d.base_hit
d['loss']=d.base_hit&~d.candidate_hit
g=d.groupby('subject').agg(n=('side','size'),switched=('switch','sum'),base=('base_hit','sum'),candidate=('candidate_hit','sum'),gain=('gain','sum'),loss=('loss','sum'),mae_base=('ae_base','mean'),mae_candidate=('ae_candidate','mean'))
g['net']=g.candidate-g.base
g['ae_delta_sum']=(g.mae_candidate-g.mae_base)*g.n
g.to_csv(out/'development_midpoint_results.csv')
print(g.round(2))
print('pooled',d[['ae_base','ae_candidate']].mean().tolist())
rng=np.random.default_rng(20261205)
idx=rng.integers(len(g),size=(50000,len(g)))
den=g.n.to_numpy()[idx].sum(axis=1)
for val,mult in [('net',100),('ae_delta_sum',1)]:
    diff=g[val].to_numpy()[idx].sum(axis=1)/den*mult
    print(val,np.quantile(diff,[.025,.975]))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
fig,(a,b)=plt.subplots(1,2,figsize=(10.4,4.8),layout='constrained')
x=np.arange(len(g))
for col,off,c,lab in [('gain',-.18,'#247860','새로 적중'),('loss',.18,'#b95238','새로 놓침')]:
    bars=a.bar(x+off,g[col],width=.34,color=c,label=lab);a.bar_label(bars,padding=2)
a.set(title='착지 ±1프레임 적중 변화',ylabel='보폭 수',ylim=(0,max(g.gain.max(),g.loss.max())+1));a.legend()
b.axhline(0,color='#555',lw=1)
delta=g.mae_candidate-g.mae_base
bars=b.bar(x,delta,color=np.where(delta<=0,'#247860','#b95238'))
b.bar_label(bars,fmt='%.2f',padding=3,fontsize=8);b.margins(y=.25)
b.set(title='평균 절대오차 변화',ylabel='중간 시점 적용 후 − 기존 (ms)')
for ax in (a,b):ax.set_xticks(x,[s[-2:] for s in g.index]);ax.set_xlabel('개발 참가자')
fig.savefig(out/'development_midpoint.png',dpi=155)
