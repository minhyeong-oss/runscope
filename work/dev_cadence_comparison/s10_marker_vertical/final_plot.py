from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
d=Path(__file__).resolve().parent
m=pd.read_csv(d/'marker.csv'); t=pd.read_csv(d.parent/'s10_gap_transfer/trajectory.csv');q=pd.read_csv(d/'lag_locked.csv')
cs=[475,641,684]
best=q[~q['clip'].isin(cs)].groupby('lag').height.median().idxmax()
pred=pd.read_csv(d.parent/'s10_three_sole/locked.csv').query("region=='whole'").set_index('clip')
gt=pd.read_csv(d.parent/'s10_gap_transfer/scored.csv',usecols=['clip','px','force']).query('px==5').set_index('clip')
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
mpl.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(3,2,figsize=(11,8),width_ratios=[2,1],layout='constrained');results=[]
for i,c in enumerate(cs):
 g=t[t['clip']==c]; f=g.frame.to_numpy(); ax,bx=axes[i]; ax2=ax.twinx()
 xx=np.arange(f.min()-2,f.max()+1,.05);z=np.interp(xx,m.frame,m.marker);zs=np.interp(xx-best,m.frame,m.marker)
 a=ax.plot(f,-g.y+g.y.max(),'o-',color='#225d85',label='영상 뒤축 (px)')
 b=ax2.plot(xx,z*1000,color='#218363',label='마커 · 기존 시차')
 h=ax2.plot(xx,zs*1000,'--',color='#218363',label='마커 +4프레임 · 진단용')
 v=pred.loc[c,'candidate'];s=gt.loc[c,'force']
 l=ax.axvline(v,color='#cc6a18',lw=1.6,label='밑창 후보');k=ax.axvline(s,color='#81307a',lw=1.6,label='힘판 접지')
 ax.set(ylabel='영상 상대 높이 (px)',title=f'F{c}  |  기존 시차에서 후보 오차 +{v-s:.2f}프레임');ax2.set_ylabel('마커 높이 (mm)')
 if i==0:fig.legend(handles=a+b+h+[l,k],loc='outside lower center',ncol=3)
 gq=q[q['clip']==c];bx.plot(gq.lag,gq.height,'o-',color='#225d85',label='높이');bx.plot(gq.lag,gq.velocity,'s:',color='#a46831',label='프레임 간 변화');bx.axvline(0,color='gray',lw=.7);bx.set(xticks=[-4,-2,0,2,4],ylim=(-1.05,1.05),ylabel='상관계수');bx.legend(fontsize=8)
 results.append((c,s,v,v-s))
axes[-1,0].set_xlabel('기존 영상 프레임');axes[-1,1].set_xlabel('마커를 뒤로 옮긴 프레임 수 (+는 영상 지연)')
fig.savefig(d/'comparison.png',dpi=160)
print(results)
