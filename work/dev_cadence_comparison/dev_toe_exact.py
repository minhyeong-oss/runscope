from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
keys=['subject','run','side','i','j','frames']; strata=keys[:3]+['frames']
p=pd.read_csv(out/'late_signals_before_score.csv',usecols=keys+['foot_index_y']).rename(columns={'foot_index_y':'toe'})
assert len(p)==129 and set(p.subject)=={'Subj'+n for n in ['05','06','07','08','09','10','12']}
p.to_csv(out/'dev_toe_exact_prescore.csv',index=False)
s=pd.read_csv(out/'dev_advance_bias_scored.csv',usecols=keys+['old_ms','delta'])
a=p.merge(s,on=keys,validate='one_to_one').query('old_ms>0').copy()
assert len(a)==98 and a.delta.ne(0).all()
a['close']=a.delta<0
print('eligible',a.groupby('subject').agg(n=('i','size'),valid=('toe','count'),close=('close','sum')))
rows=[];groups=[]
for key,g in a.dropna(subset=['toe']).groupby(strata):
 x=g[g.close].toe.to_numpy();y=g[~g.close].toe.to_numpy()
 if not len(x)*len(y):continue
 diff=x[:,None]-y
 rows.append([*key,len(x),len(y),np.median(x),np.median(y),(diff>0).sum(),(diff==0).sum(),diff.size])
 groups.append(g)
b=pd.DataFrame(rows,columns=strata+['closer','farther','median_close','median_far','wins','ties','pairs'])
print(b.round(3).to_string(index=False))
print('matched',sum(map(len,groups)))
b.to_csv(out/'dev_toe_exact_groups.csv',index=False)
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(10,1.15*len(groups)+2.4),layout='constrained')
for row,g in enumerate(groups):
 for flag,offset,color in [(True,-.12,'#0b7b71'),(False,.12,'#c15939')]:
    v=np.sort(g[g.close==flag].toe);y=row+offset
    ax.scatter(v,y+np.linspace(-.045,.045,len(v)),color=color,s=45,alpha=.8,label=('가까워짐' if flag else '멀어짐') if row==0 else None)
    ax.plot(np.median(v),y,'|',ms=18,mew=2,color='black',zorder=4)
ax.axvline(0,ls=':',color='#666')
ax.set_yticks(range(len(b)),[f'{r.subject[-2:]}번 · run{r.run} · '+('오른발' if r.side=='right' else '왼발')+f' · {r.frames}프레임\n가까워짐 {r.closer} / 멀어짐 {r.farther}' for r in b.itertuples()])
ax.invert_yaxis();ax.set_xlabel('이른 후보 → 기존 후보의 발끝 수직 변위 (화면 높이 %, 아래 +)')
ax.legend();ax.set_title('동일 조건 안의 보폭별 비교 · 점 하나는 한 보폭, 검은 선은 그룹 중앙값')
fig.savefig(out/'dev_toe_exact.png',dpi=160)
