from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
out=Path(__file__).resolve().parent
d=pd.read_csv(out/'warning_position_prescore.csv',usecols=['subject','run','side','source_row','start_pct','mid_pct','end_pct'])
assert len(d)==13 and d.source_row.is_unique and d.mid_pct.between(0,100).all()
assert (d.start_pct<d.end_pct).all()
d['contained']=(d.start_pct>=0)&(d.end_pct<=100)
d.to_csv(out/'containment_prescore.csv',index=False)
sc=pd.read_csv(out/'scored.csv',usecols=['source_row','old','new'])
g=d.merge(sc,on='source_row',validate='one_to_one')
assert len(g)==13
groups=['복구','손실','그대로']
g['result']=np.select([~g.old&g.new,g.old&~g.new],groups[:2],default=groups[2])
g.to_csv(out/'containment_scored.csv',index=False)
counts=pd.crosstab(g.contained,g.result).reindex(index=[True,False],columns=groups,fill_value=0)
print(counts);print(g.groupby(['contained','result']).source_row.agg(list))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
x=np.arange(2)
for j,(col,color) in enumerate(zip(groups,['#197861','#b34c37','#536c88'])):
    bars=ax.bar(x+(j-1)*.22,counts[col],width=.2,label=col,color=color)
    ax.bar_label(bars,padding=3)
ax.set(xticks=x,xticklabels=[f'{k} ({n}보폭)' for k,n in zip(['두 프레임 모두 안','한쪽 이상 밖'],counts.sum(axis=1))],ylabel='보폭 수',ylim=(0,counts.to_numpy().max()+1.2),title='경고 프레임 쌍의 포함 여부와 Ridge 전환 결과')
ax.set_yticks(range(int(counts.to_numpy().max())+1));ax.legend(ncol=3);ax.spines[['top','right']].set_visible(False)
fig.savefig(out/'warning_containment.png',dpi=160)
