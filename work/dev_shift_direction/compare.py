from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
src=out.parent/'dev_landing_delay_gate'
keys=['subject','source_row','run','side']
d=pd.read_csv(src/'decisions_before_scoring.csv',usecols=keys+['R','H'])
assert d.source_row.is_unique and len(d)==460 and set(d.subject)=={'Subj'+s for s in ['05','06','07','08','09','10','12']}
d['shift_ms']=1000*(d.H-d.R)
d['direction']=np.select([d.H<d.R,d.H>d.R],['early','late'],default='same')
d['selected_s']=np.maximum(d.R,d.H)
d.to_csv(out/'directions_prescore.csv',index=False)
ref=pd.read_csv(src/'scored.csv',usecols=keys+['Rerr','Herr','Uhit'])
d=d.merge(ref,on=keys,validate='one_to_one')
assert len(d)==460
d['ridge']=d.Rerr.abs()<=1000/33+1e-9
d['hybrid']=d.Herr.abs()<=1000/33+1e-9
d['gain']=~d.ridge & d.hybrid
d['loss']=d.ridge & ~d.hybrid
d['rule']=np.where(d.direction=='early',d.ridge,d.hybrid)
assert (d.rule==d.Uhit).all() and d.ridge.sum()==292 and d.hybrid.sum()==322
d.to_csv(out/'strides_scored.csv',index=False)
def stats(cols):
    return d.groupby(cols).agg(n=('source_row','size'),gain=('gain','sum'),loss=('loss','sum'),ridge=('ridge','sum'),hybrid=('hybrid','sum'),rule=('rule','sum'))
g=stats(['subject','side','direction'])
g.to_csv(out/'counts_by_foot.csv')
print(stats(['direction']));print(stats(['subject']));print(g.loc[['Subj10','Subj12']])
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
fig,axs=plt.subplots(1,2,figsize=(12,8),layout='constrained',sharey=True)
pairs=sorted(set(zip(d.subject,d.side)))
maxcount=int(g[['gain','loss']].max().max())
for ax,direction,title in zip(axs,['early','late'],['하이브리드가 앞당긴 보폭','하이브리드가 늦춘 보폭']):
    part=g.xs(direction,level='direction').reindex(pd.MultiIndex.from_tuples(pairs),fill_value=0)
    yy=np.arange(len(part))
    for col,off,color,label in [('gain',-.16,'#157761','Ridge가 놓쳤고 하이브리드가 복구'),('loss',.16,'#b24e35','Ridge가 맞혔고 하이브리드가 놓침')]:
        bars=ax.barh(yy+off,part[col],height=.30,color=color,label=label)
        ax.bar_label(bars,padding=2,fontsize=8)
    ax.set(xlim=(0,maxcount+3),xlabel='보폭 수',title=title)
    for j,n in enumerate(part.n): ax.text(.99,j,f'n={n}',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=7,color='#565b63')
    ax.grid(axis='x',alpha=.15)
axs[0].set_yticks(np.arange(len(pairs)),[f'{s[-2:]}  {"왼발" if leg=="left" else "오른발"}' for s,leg in pairs]);axs[0].invert_yaxis()
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
fig.suptitle('착지 ±1프레임 · 참가자와 발별 예측 변화')
fig.savefig(out/'paired_direction.png',dpi=155)
