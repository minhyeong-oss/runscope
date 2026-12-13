from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'review_budget77_prescore.csv').query("scope=='current'").sort_values(['overlap','source_row'],ascending=[False,True]).copy()
assert len(d)==77 and d.source_row.is_unique and set(d.subject)=={'Subj'+x for x in ['05','06','07','08','09','10','12']}
g=d.groupby('subject')
for b in [10,20,30]:
    assert np.array_equal(d[str(b)],np.arange(77)<np.ceil(77*b/100))
    d[f'local{b}']=g.cumcount()<np.ceil(g.subject.transform('size')*b/100)
    d[f'equal{b}']=np.arange(77)<d[f'local{b}'].sum()
d.to_csv(p/'subject_budget77_prescore.csv',index=False)
truth=pd.read_csv(p.parent/'dev_shift_direction/swap_fallback/scored.csv',usecols=['source_row','subject','Herr'])
d=d.merge(truth,on=['subject','source_row'],how='left',validate='one_to_one')
assert d.Herr.notna().all()
d['error']=d.Herr.abs()>1000/33+1e-9
rows=[]
for sub,s in [('전체',d),*d.groupby('subject')]:
 for b in [10,20,30]:
    for mode in ['','local','equal']:
        flag=s[f'{mode}{b}']; e=s.error
        rows.append([sub,b,mode or 'global',len(s),sum(e),sum(flag),sum(flag&e),sum(flag&~e)])
a=pd.DataFrame(rows,columns=['subject','budget','mode','n','errors','review','tp','fp'])
a.to_csv(p/'subject_budget77_counts.csv',index=False)
print(a[a.subject.isin(['전체','Subj05','Subj10'])].to_string(index=False))
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,axs=plt.subplots(1,3,figsize=(13,6.2),sharey=True,sharex=True,layout='constrained')
for ax,b in zip(axs,[10,20,30]):
    for mode,off,alpha in [('global',-.19,.45),('local',.19,1)]:
        s=a[(a.budget==b)&(a.subject!='전체')&(a['mode']==mode)]
        y=np.arange(len(s))+off
        ax.barh(y,s.tp,height=.30,color='#087e78',alpha=alpha)
        ax.barh(y,s.fp,left=s.tp,height=.30,color='#cf8234',alpha=alpha)
        for yy,v in zip(y,s.itertuples()):ax.text(v.review+.13,yy,f'{v.tp} / {v.fp}',va='center',fontsize=8)
    ax.set(yticks=np.arange(len(s)),yticklabels=[f'{v.subject[-2:]}번 · 오차 {v.errors}건' for v in s.itertuples()],title=f'상위 {b}%',xlabel='검토한 착지 수',xlim=(0,9))
axs[0].invert_yaxis()
fig.suptitle('양발 근접도 검토 순위 비교\n옅은 위 막대 = 전체 순위   ·   진한 아래 막대 = 참가자별 순위   |   초록 = 찾은 오차   ·   주황 = 불필요 경고')
fig.savefig(p/'subject_budget77.png',dpi=160)
