from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent;k=['run','i','j']
q=pd.read_csv(out/'late_signals_before_score.csv').query("subject=='Subj08' and side=='right' and frames==1")
a=q.merge(pd.read_csv(out/'s08_direction_prescore.csv')[k+['oldF','earlyF']],on=k,validate='one_to_one')
a['toe']=a.foot_index_y
a['prob']=100*(a.p_old-a.p_early)
assert len(a)==24 and a[['toe','prob']].notna().all().all()
a['down']=a.toe>0;a['both']=a.down&(a.prob>0)
# Fixed diagnostic: equal weight to within-trial ranks, larger = expected closer.
for col in ['down','prob','toe']:
 a['rank_'+col]=a.groupby('run')[col].rank(pct=True,method='average')
a['combined']=(a.rank_down+a.rank_prob)/2
a['continuous']=(a.rank_toe+a.rank_prob)/2
a.to_csv(out/'s08_joint24_prescore.csv',index=False)
ref=pd.read_csv(out/'dev_advance_bias_scored.csv').query("subject=='Subj08' and side=='right'")[k+['delta','old_ms']]
a=a.merge(ref,on=k,validate='one_to_one');a['closer']=a.delta<0
assert a.old_ms.gt(0).all() and sum(a.closer)==12
a.to_csv(out/'s08_joint24_scored.csv',index=False)
def pair_counts(g,col):
 x=g.loc[g.closer,col].to_numpy(dtype=float);y=g.loc[~g.closer,col].to_numpy(dtype=float)
 return ((x[:,None]>y).sum()+.5*(x[:,None]==y).sum(),len(x)*len(y))
print(a.groupby(['run','closer']).agg(n=('toe','size'),down=('down','sum'),both=('both','sum'),toe=('toe','median'),prob=('prob','median')).round(2))
for col in ['down','toe','prob','combined','continuous']:
 vals=[pair_counts(g,col) for _,g in a.groupby('run')]
 print(col,vals,np.sum(vals,axis=0))
print('minus examples', [pair_counts(g,'combined') for _,g in a[~a.oldF.isin([687,513])].groupby('run')])
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(3,2,figsize=(12,10),layout='constrained',sharex='col',gridspec_kw={'height_ratios':[1,1.8,1]})
for row,(run,g) in enumerate(a.groupby('run')):
 g=g.sort_values('oldF');x=np.arange(len(g));colors=np.where(g.closer,'#137f73','#ba5437')
 for col,key in enumerate(['toe','prob']):
    ax=axs[row,col];ax.barh(x,g[key],color=colors,height=.65);ax.axvline(0,color='#555',lw=.8)
    ax.set_yticks(x,[f'F{r.oldF}→{r.earlyF}' for r in g.itertuples()] if col==0 else ['']*len(x));ax.invert_yaxis()
    ax.set_title(f'run{run} · '+['발끝 수직 변위 (화면 높이 %, 아래 +)','TCN 착지 확률 순변화 (%p)'][col],fontsize=11)
fig.suptitle('08번 오른발 · 같은 행은 같은 보폭 · 초록 = 앞당겨 가까워짐, 주황 = 멀어짐\n두 신호 모두 이른 후보에서 기존 후보까지 시간순으로 계산')
fig.savefig(out/'s08_joint24.png',dpi=160)
