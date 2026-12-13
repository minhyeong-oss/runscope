from pathlib import Path
import pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
d=Path(__file__).resolve().parent
e=pd.read_csv(d.parents[1]/'experiments/twente_reference_109_baselines/landing_events.csv')
keys=['subject','run','side','candidate_frame']
models=['timing','twente_hybrid'];e=e[e.model.isin(models)].copy()
assert (e.groupby(keys).force_ic_video_s.nunique()==1).all()
e['err']=(e.predicted_ic_video_s-e.force_ic_video_s)*1000
assert np.allclose(e.err,e.signed_error_ms)
p=e.pivot(index=keys,columns='model',values='err').reset_index()
assert len(p)==109 and not p.isna().any().any()
tol=1000/33;a=p.timing.abs()<=tol+1e-9;b=p.twente_hybrid.abs()<=tol+1e-9
cats=['T','H','both','neither'];p['class']=np.select([a&~b,b&~a,a&b],cats[:3],default=cats[3]);p['move']=p.twente_hybrid-p.timing
p.to_csv(d/'paired_errors.csv',index=False)
table=p.groupby(keys[:3]+['class']).size().unstack(fill_value=0).reindex(columns=cats,fill_value=0)
table.to_csv(d/'paired_counts.csv');print(table.to_string())
for s,g in p.groupby('subject'):
 print(s,g[models].mean(),g[models].median(),g['move'].agg(['mean','median']))
 print(g.groupby('class').agg(n=('move','size'),shift=('move','median'),T=('timing','median'),H=('twente_hybrid','median')).round(2))
 for k in ['T','H']:
  v=g[g['class']==k][models[k=='T']]
  print(k,(v < -tol).sum(),(v>tol).sum())
print('eligible counts',p.groupby('subject')['run'].value_counts())
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
mpl.rcParams['axes.unicode_minus']=False
name=lambda r,side:f'run{r} · '+('왼발' if side=='left' else '오른발')
colors=['#b75a24','#067f78','#7593ac','#d4dae0']
fig,axs=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
for ax,(s,tab) in zip(axs,table.groupby(level=0)):
 y=np.arange(len(tab));base=np.zeros(len(y))
 for k,l,col in zip(cats,['시간 규칙만','하이브리드만','둘 다 적중','둘 다 놓침'],colors):
  n=tab[k].values;ax.barh(y,n,left=base,color=col,label=l,height=.57)
  for j,v in enumerate(n):
   if v:ax.text(base[j]+v/2,j,str(v),ha='center',va='center',color='black' if k=='neither' else 'white')
  base+=n
 ax.set(yticks=y,yticklabels=[name(r,side) for _,r,side in tab.index],xlabel='보폭 수',title=s[-2:]+'번');ax.invert_yaxis();ax.set_xlim(0,21)
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=4);fig.savefig(d/'paired_counts.png',dpi=160)
fig,axs=plt.subplots(1,2,figsize=(12,7),sharey=False,layout='constrained')
for ax,(s,g) in zip(axs,p.groupby('subject')):
 ordered=list(g.groupby(['run','side']));ys=[];labs=[]
 for j,((r,side),part) in enumerate(ordered):
  offsets=np.linspace(-.36,.36,len(part));ys.append(j);labs.append(name(r,side))
  for z,row in zip(offsets,part.itertuples(index=False)):
   yy=j+z;ax.plot([row.timing,row.twente_hybrid],[yy,yy],color='#bdc4cc',lw=.8)
   ax.scatter(row.timing,yy,color=colors[0],s=16,marker='s');ax.scatter(row.twente_hybrid,yy,color=colors[1],s=18)
 ax.axvspan(-tol,tol,color='#def1e4',zorder=-2);ax.axvline(0,color='#638377',lw=.8)
 ax.set(yticks=ys,yticklabels=labs,xlim=(p[models].min().min()-5,p[models].max().max()+5),xlabel='예측 - 힘판 접지 (ms)',title=s[-2:]+'번');ax.tick_params(labelleft=True)
 ax.set_ylim(len(ordered)-.45,-.55)
fig.suptitle('주황 사각형  시간 규칙   ·   청록 원  하이브리드   |   가로선 하나가 같은 보폭')
# Independent group labels for each runner
for ax in axs: ax.get_shared_y_axes()
fig.savefig(d/'paired_offsets.png',dpi=160)
