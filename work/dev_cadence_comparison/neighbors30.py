from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
out=Path(__file__).resolve().parent
keys=['subject','run','side','source_row']
d=pd.read_csv(out/'prescore.csv').sort_values(['subject','run','side','start'])
assert len(d)==460 and d.source_row.is_unique and set(d.subject)=={'Subj'+s for s in ('05','06','07','08','09','10','12')}
group=d.groupby(keys[:3])
d['prev_H']=group.H.shift(1);d['next_H']=group.H.shift(-1)
d=d[d.neighbors].copy()
d['before_ms']=1000*(d.H-d.prev_H);d['after_ms']=1000*(d.next_H-d.H)
d['shift_ms']=(d.after_ms-d.before_ms)/4
assert len(d)==332 and np.allclose(d.rhythm,d.H+d.shift_ms/1000,rtol=0,atol=1e-9)
d.to_csv(out/'neighbors_prescore.csv',index=False)
sc=pd.read_csv(out.parent/'dev_shift_direction/swap_fallback/scored.csv',usecols=keys+['Herr'])
d=d.merge(sc,on=keys,validate='one_to_one')
d['new_err']=d.Herr+d.shift_ms
tol=1000/33
a=d.Herr.abs()<=tol+1e-9;b=d.new_err.abs()<=tol+1e-9
d['result']=np.select([~a & b,a & ~b],['복구','손실'],default='동일')
q=d[d.result!='동일'].sort_values(keys)
assert q.result.value_counts().to_dict()=={'복구':23,'손실':7}
q.to_csv(out/'neighbors30_scored.csv',index=False)
print(pd.crosstab(q.subject,q.result))
for k,g in q.groupby('result'):
 print(k,len(g),'later',sum(g.shift_ms>0),'abs shift median/min/max',g.shift_ms.abs().agg(['median','min','max']).round(2).tolist(),'med |H| / |new|',g[['Herr','new_err']].abs().median().round(2).tolist(),'same direction as error',sum(g.shift_ms*g.Herr>0))
print(q[['subject','source_row','result','before_ms','after_ms','Herr','shift_ms','new_err']].round(1).to_string(index=False))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,(l,r)=plt.subplots(1,2,figsize=(12,12),layout='constrained',sharey=True)
q=q.sort_values(['subject','run','side','source_row'])
for j,row in enumerate(q.itertuples()):
 color='#1a7766' if row.result=='복구' else '#ac4b30'
 l.plot([row.before_ms,row.after_ms],[j,j],color=color)
 l.scatter(row.before_ms,j,marker='o',facecolor='white',edgecolor=color);l.scatter(row.after_ms,j,marker='x',color=color)
 r.plot([row.Herr,row.new_err],[j,j],color=color)
 r.scatter(row.Herr,j,marker='o',facecolor='white',edgecolor=color);r.scatter(row.new_err,j,marker='x',color=color)
 if j and q.subject.iloc[j-1]!=row.subject:
    for ax in (l,r):ax.axhline(j-.5,color='#aaa',lw=.75)
l.set(yticks=range(len(q)),yticklabels=[f'{x.subject[-2:]} · {x.run} {"좌" if x.side=="left" else "우"} #{x.source_row}  {x.result}' for x in q.itertuples()],xlabel='같은 발의 예측 간격 (ms)',title='○ 직전→현재     × 현재→직후')
l.tick_params(axis='y',labelsize=8);l.invert_yaxis()
r.axvspan(-tol,tol,color='#dcece2',alpha=.65,zorder=0);r.axvline(0,color='#444',ls=':',lw=1)
r.set(title='○ 기존 하이브리드     × 리듬 보정',xlabel='힘판보다 빠름 ← 착지 오차 (ms) → 늦음')
fig.suptitle('참가자별 30보폭 · 초록은 복구, 주황은 새로 놓침\n왼쪽은 영상 예측만으로 계산 · 오른쪽 녹색 음영은 힘판 기준 ±1프레임')
fig.savefig(out/'neighbors30.png',dpi=160)
