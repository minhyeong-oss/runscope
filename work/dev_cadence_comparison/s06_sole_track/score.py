from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
d=Path(__file__).resolve().parent
t=pd.read_csv(d/'locked.csv').merge(pd.read_csv(d.parent/'s06_sole_auto/scores.csv'),validate='one_to_one').sort_values('fixed')
assert len(t)==10
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
mpl.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(8,5.5),layout='constrained');ax.axvspan(-1,1,color='#dff2e6');ax.axvline(0,color='gray',lw=.8)
y=np.arange(len(t))
for k,off,m,col,l in [('auto',-.13,'s','#717a89','기존 윤곽'),('new',.13,'o','#006f85','같은 신발 뒤축 추적')]:
 e=t[k]-t.force;t[k+'_error']=e;t[k+'_hit']=e.abs()<=1
 ax.scatter(e,y+off,marker=m,color=col,label=l);ax.scatter(np.full(e.isna().sum(),2.9),y[e.isna()]+off,color=col,marker='x')
ax.axvline(2.5,color='gray',ls=':');ax.set(xticks=[-2,-1,0,1,2,2.9],xticklabels=['-2','-1','0','+1','+2','미검출'],yticks=y,yticklabels=['F%d'%i for i in t.fixed],xlabel='영상 후보 - 힘판 접지 (프레임)',ylabel='보폭 (기존 +1 후보 번호)',title='06번 run99 오른발  |  같은 벨트선 · 3 px 이하 2프레임 연속');ax.invert_yaxis();fig.legend(loc='outside lower center',ncol=2);fig.savefig(d/'comparison.png',dpi=160)
print(t[['fixed','auto','new','auto_error','new_error','auto_hit','new_hit']].round(3).to_string(index=False));t.to_csv(d/'scored.csv',index=False)
