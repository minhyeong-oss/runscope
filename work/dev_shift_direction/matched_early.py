from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager
out=Path(__file__).resolve().parent
keys=['subject','run','side']
f=pd.read_csv(out/'early_features_prescore.csv')
cases=pd.read_csv(out/'early13_values.csv',usecols=keys+['source_row'])
f=f.merge(cases[keys].drop_duplicates(),on=keys,validate='many_to_one')
h,t=f.heel_x,f.foot_index_x
f['motion']=np.select([h.isna()|t.isna(),(h>0)&(t>0),(h<0)&(t<0)],['unknown','right','left'],default='mixed/zero')
f.to_csv(out/'matched_early_prescore.csv',index=False)
scores=pd.read_csv(out/'strides_scored.csv',usecols=['source_row','ridge','hybrid','direction'])
d=f.merge(scores,on='source_row',validate='one_to_one')
assert len(d)==len(f) and d.direction.eq('early').all()
d['group']=np.select([~d.ridge & d.hybrid,d.ridge & ~d.hybrid,d.ridge & d.hybrid],['gain','loss','both'],default='neither')
assert set(d.loc[d.ridge!=d.hybrid,'source_row'])==set(cases.source_row)
d=d.sort_values(keys+['group','source_row'])
d.to_csv(out/'matched_early_roster.csv',index=False)
print(pd.crosstab([d.subject,d.run,d.side,d.group],d.motion).to_string())
print(d[['subject','run','side','group','source_row','heel_x','foot_index_x']].round(2).to_string(index=False))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
labels={'gain':'복구','loss':'손실','both':'둘 다 적중','neither':'둘 다 실패'}
colors={'gain':'#9a421a','loss':'#9a421a','both':'#206689','neither':'#706192'}
fig,axes=plt.subplots(3,2,figsize=(13,11),layout='constrained',sharex=True)
groups=list(d.groupby(keys))
assert len(groups)==6
for ax,((s,run,side),g) in zip(axes.flat,groups):
    g=g.assign(control=g.ridge==g.hybrid).sort_values(['control','group','source_row'])
    for i,r in enumerate(g.itertuples()):
        c=colors[r.group]
        if r.motion=='unknown':
            ax.text(.1,i,'좌표 누락',va='center',fontsize=8);continue
        ax.plot([r.heel_x,r.foot_index_x],[i,i],color=c,lw=1)
        ax.scatter(r.heel_x,i,marker='o',facecolors='white',edgecolors=c,s=48)
        ax.scatter(r.foot_index_x,i,marker='x',color=c,s=35)
    ax.axvline(0,color='gray',ls=':',lw=1)
    ax.set(title=f'{s[-2:]}번 · run{run} · '+('왼발' if side=='left' else '오른발'),yticks=np.arange(len(g)),yticklabels=[f'{labels[r.group]}  #{r.source_row}' for r in g.itertuples()],ylim=(len(g)-.5,-.5),xlabel='화면 왼쪽 ← 변위 (% 너비) → 오른쪽')
    ax.tick_params(labelsize=8)
fig.suptitle('하이브리드 시점에서 Ridge 시점까지의 수평 이동  |  ○ 뒤꿈치   × 발끝')
fig.savefig(out/'matched_early.png',dpi=150)
