from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
keys=['subject','run','side','source_row']
d=pd.read_csv(out/'prescore.csv', usecols=keys+['H','R','switch']).query('switch').copy()
assert len(d)==13 and d.source_row.is_unique and set(d.subject)<=set('Subj'+s for s in ('05','06','07','08','09','10','12'))
d['M']=(d.H+d.R)/2
d.to_csv(out/'midpoint_prescore.csv',index=False)
score=pd.read_csv(out/'scored.csv',usecols=keys+['Herr','Rerr'])
d=d.merge(score,on=keys,validate='one_to_one').sort_values('source_row')
force=d.H-d.Herr/1000
assert np.allclose(force,d.R-d.Rerr/1000,atol=1e-9,rtol=0)
d['Merr']=(d.M-force)*1000
tol=1000/33
for m in 'HMR':
    d[m+'hit']=d[m+'err'].abs()<=tol+1e-9
d.to_csv(out/'midpoint_scores.csv',index=False)
print(d[['source_row','Herr','Merr','Rerr','Hhit','Mhit','Rhit']].round(2).to_string(index=False))
print(d[['Hhit','Mhit','Rhit']].sum())
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(10,6.6),layout='constrained')
y=np.arange(len(d));ax.axvspan(-tol,tol,color='#e3efe8',label='±1프레임');ax.axvline(0,color='#52635a',ls=':')
ax.hlines(y,d.Herr,d.Rerr,color='#a9aba9',lw=1.2)
for m,label,c,mark in [('H','하이브리드','#34729c','o'),('M','중간 시점','#bc5720','D'),('R','Ridge','#523557','x')]:
    ax.scatter(d[m+'err'],y,s=52,c=c,marker=mark,label=label,zorder=3)
ax.set(yticks=y,yticklabels=[f'{r.subject[-2:]} · run{r.run} · #{r.source_row}' for r in d.itertuples()],xlabel='힘판보다 빠름 ← 착지 오차 (ms) → 늦음',title='Ridge 전환 대상 13보폭 · 세 착지 시점의 부호 오차')
ax.invert_yaxis();fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncol=4)
fig.savefig(out/'midpoint_errors.png',dpi=155)
