from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
d=Path(__file__).resolve().parent
r=pd.read_csv(d/'locked_candidates.csv').merge(pd.read_csv(d.parent/'s06_sole_track/scored.csv',usecols=['clip','fixed','force']),validate='many_to_one',on='clip').sort_values(['fixed','px'])
r['error']=r.candidate-r.force
r['hit']=r.error.abs().le(1)
r.to_csv(d/'scores.csv',index=False)
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
mpl.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(8.5,6),layout='constrained')
ax.axvspan(-1,1,color='#e0f3e9');ax.axvline(0,color='#739186',lw=.7)
for j,(px,g) in enumerate(r.groupby('px')):
    y=np.arange(len(g))+(j-1)*.22
    ax.scatter(g.error.fillna(2.2),y,marker=['o','s','D'][j],color=['#384f6a','#c75a19','#007c72'][j],label=f'{px} px',s=34)
    tp=g.hit.sum();n=g.candidate.count();print(px,tp,n,2*tp/(n+len(g)))
ax.axvline(1.8,color='#aaa',lw=.7);ax.set(yticks=range(10),yticklabels=['F%d'%v for v in sorted(r.fixed.unique())],xticks=[-1,0,1,1.5,2.2],xticklabels=['-1','0','+1','+1.5','미검출'],xlim=(-1.35,2.55),xlabel='자동 접촉 - 힘판 접지 (프레임)',title='06번 run99 오른발  ·  뒤축 간격 기준별 접촉 오차');ax.invert_yaxis();ax.grid(axis='y',alpha=.2);fig.legend(loc='outside lower center',ncol=3);fig.savefig(d/'strides.png',dpi=165)
print(r.pivot(index='fixed',columns='px',values='error').round(3))
