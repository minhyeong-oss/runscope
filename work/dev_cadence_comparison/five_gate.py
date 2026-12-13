from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
keys=['subject','run','side','source_row']
d=pd.read_csv(out/'prescore.csv',usecols=keys+['H','rhythm','neighbors'])
ctx=pd.read_csv(out/'five_context_prescore.csv',usecols=keys+['outer_before','outer_after'])
d=d.merge(ctx,on=keys,how='left',validate='one_to_one')
assert len(d)==460 and d.source_row.is_unique and set(d.subject)=={'Subj'+s for s in ('05','06','07','08','09','10','12')}
assert d.neighbors.sum()==332 and (d.outer_before.notna()==d.neighbors).all() and (d.outer_after.notna()==d.neighbors).all()
d['five']=d.outer_before.eq(True)&d.outer_after.eq(True)
d['candidate']=np.where(d.five,d.rhythm,d.H)
d.to_csv(out/'five_gate_prescore.csv',index=False)
score=pd.read_csv(out.parent/'dev_shift_direction/swap_fallback/scored.csv',usecols=keys+['Herr'])
d=d.merge(score,on=keys,validate='one_to_one')
for k in ['H','rhythm','candidate']:
    e=(d[k]-d.H)*1000+d.Herr
    d[k+'_ae']=abs(e);d[k+'_hit']=abs(e)<=1000/33+1e-9
d['gain']=~d.H_hit & d.rhythm_hit
d['loss']=d.H_hit & ~d.rhythm_hit
assert d.H_hit.sum()==322 and d.rhythm_hit.sum()==338
def stats(rows,by):
    g=rows.groupby(by).agg(n=('side','size'),gain=('gain','sum'),loss=('loss','sum'))
    for col in ['gain','loss']:g[col+'_pct']=100*g[col]/g.n
    return g
e=d[d.neighbors]
g=stats(e,['subject','five']); print(g.round(2));print(stats(e,'five').round(2))
g.to_csv(out/'five_gate_rates.csv')
s=d.groupby('subject').agg(n=('side','size'),base=('H_hit','sum'),all_rhythm=('rhythm_hit','sum'),gate=('candidate_hit','sum'))
s.to_csv(out/'five_gate_results.csv');print(s);print(d[['H_ae','rhythm_ae','candidate_ae']].mean())
idx=np.random.default_rng(20261205).integers(7,size=(50000,7))
print('paired bootstrap pp',np.quantile(100*(s.gate-s.base).to_numpy()[idx].sum(axis=1)/s.n.to_numpy()[idx].sum(axis=1),[.025,.975]))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
fig,axes=plt.subplots(2,1,figsize=(11,7),layout='constrained',sharey=True)
for ax,flag in zip(axes,[True,False]):
    part=g.xs(flag,level='five').reindex(s.index)
    x=np.arange(len(part))
    for k,off,c,label in [('gain',-.18,'#187765','복구'),('loss',.18,'#b74b36','손실')]:
        bars=ax.bar(x+off,part[k+'_pct'],width=.32,color=c,label=label)
        ax.bar_label(bars,labels=[f'{int(count)}건\n{rate:.1f}%' if pd.notna(count) else '' for count,rate in zip(part[k],part[k+'_pct'])],fontsize=8,padding=2)
    ax.set(xticks=x,xticklabels=[f'{sub[-2:]}번 (n={int(n) if pd.notna(n) else 0})' for sub,n in part.n.items()],title='연속 5보폭 '+('확보' if flag else '미확보'),ylabel='그룹 전체 대비 (%)',ylim=(0,max(g.gain_pct.max(),g.loss_pct.max())*1.35+2))
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
fig.suptitle('리듬 보정 대상 332보폭 · 같은 참가자·그룹 안에서 계산한 착지 ±1프레임 변화')
fig.savefig(out/'five_gate_rates.png',dpi=155)
