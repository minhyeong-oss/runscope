from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
import pandas as pd,numpy as np
d=Path(__file__).resolve().parent
t=pd.read_csv(d/'auto_locked.csv').merge(pd.read_csv(d.parent/'s06_wide/comparison.csv'),validate='one_to_one').sort_values('fixed')
assert len(t)==10
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
mpl.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(2,5,figsize=(14,6),sharex=True,layout='constrained')
g=pd.read_csv(d/'gap.csv')
for ax,r in zip(axes.flat,t.itertuples()):
 a=g[g['clip']==r.clip];x=a.frame-r.slow
 ax.plot(x,a.gap,'o-',color='#485b69',ms=3);ax.axhline(3,color='#aaa',ls=':');ax.axhline(0,color='#aaa',lw=.6)
 for k,color,st in [('fixed','#6e55a0',':'),('sole','#00977a','--'),('auto','#d06722','-')]:
  v=getattr(r,k)
  if pd.notna(v):ax.axvline(v-r.slow,color=color,ls=st,alpha=.8)
 ax.set_title(f'기존 F{int(r.fixed)}'+(' · 미검출' if pd.isna(r.auto) else ''));ax.set_xticks([0,2,4,6,8])
fig.supxlabel('영상에서 판독한 감속 이후 프레임  |  보라 점선 기존 +1   ·   초록 파선 직접 판독   ·   주황 실선 자동');fig.supylabel('추정 밑창–벨트 간격 (px)');fig.savefig(d/'gaps.png',dpi=150)
fig,ax=plt.subplots(figsize=(8,5),layout='constrained');y=np.arange(len(t));ax.axvspan(-1,1,color='#ddf1e2')
for k,c,off,m,l in [('fixed','#6e55a0',-.2,'s','기존 +1'),('sole','#00977a',0,'D','직접 판독'),('auto','#d06722',.2,'o','자동 접촉')]:
 err=t[k]-t.force;hit=err.abs().le(1);ax.scatter(err,y+off,color=c,marker=m,label=l);t[k+'_hit']=hit;print(k,'hits',hit.sum(),'n',err.count())
 for yy in y[err.isna()]:ax.text(2.1,yy,'미검출',color=c,va='center')
ax.axvline(0,lw=.7,color='grey');ax.set(yticks=y,yticklabels=['F%d'%n for n in t.fixed],xlabel='선택 프레임 - 힘판 접지 (프레임)',ylabel='보폭 (기존 후보)',xlim=(-5,3.2));ax.invert_yaxis();ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.13));fig.savefig(d/'events.png',dpi=150)
print(t[['fixed','auto','sole','auto_hit']].to_string(index=False));t.to_csv(d/'scores.csv',index=False)
