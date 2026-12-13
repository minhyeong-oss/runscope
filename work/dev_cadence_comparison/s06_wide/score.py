import pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
t=pd.read_csv('locked.csv').sort_values('start')
ref=pd.read_csv('../s06_slow_other/scored.csv')
for i,r in t.iterrows():
 s=ref[ref.start.between(r.start,r.start+15)]
 assert len(s)==1 and s.toe.notna().all()
 t.loc[i,['fixed','force']]=s.iloc[0][['fixed','force']].values
t.to_csv('comparison.csv',index=False)
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
mpl.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(8,5.8),layout='constrained');ax.axvspan(-1,1,color='#def3df');ax.axvline(0,lw=.9,color='#58785e')
y=np.arange(len(t))
for k,offset,name,col,m in [('fixed',-.20,'기존 유사 장면 +1','#475d9b','s'),('slow',0,'영상 앞코 첫 감속','#df7728','D'),('sole',.20,'영상 밑창 첫 접촉','#008176','o')]:
 e=t[k]-t.force;ax.scatter(e,y+offset,color=col,marker=m,label=name,s=48);print(k, e.mean(),np.abs(e).mean(),np.sum(np.abs(e)<=1),e.min(),e.max())
ax.set(yticks=y,yticklabels=[f'F{n:.0f}' for n in t.fixed],ylabel='보폭 (기존 후보 프레임)',xlabel='영상에서 고른 시각 - 힘판 접지 (프레임, 음수는 빠름)',title='06번 run99 오른발 10보폭  |  힘판 접지를 0에 맞춘 비교',xlim=(-5.5,1.55));ax.invert_yaxis();ax.grid(axis='y',alpha=.2);fig.legend(loc='outside lower center',ncol=3);fig.savefig('comparison.png',dpi=165)
print(t.to_string(index=False));print('diff', (t.sole-t.slow).describe())
