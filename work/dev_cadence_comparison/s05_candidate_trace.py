from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
a=pd.read_csv(out/'s05_ridge_prescore.csv')
d=pd.read_csv(out/'prescore.csv',usecols=['source_row','subject','run','side','start','R']).rename(columns={'source_row':'id','R':'saved_ridge'})
a=a.merge(d,on='id',validate='one_to_one')
assert list(a.id)==[15,69,81] and set(a.subject)=={'Subj05'} and set(a.side)=={'right'} and np.allclose(a.R,a.saved_ridge,rtol=0,atol=1e-9)
for name,first,second in [('candidate_visual','start','visual'),('offset_lo','Rlo','start'),('offset_grid','R','start'),('ridge_visual','R','visual')]:
    a[name]=1000*(a[first]-a[second])
assert np.allclose(a.candidate_visual+a.offset_grid,a.ridge_visual)
a.to_csv(out/'s05_candidate_prescore.csv',index=False)
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,3.6),layout='constrained',sharey=True)
for j,r in enumerate(a.itertuples()):
    ax.barh(j-.14,r.candidate_visual,.25,color='#197a79',label='영상 → 후보' if j==0 else None)
    ax.barh(j+.14,r.offset_grid,.25,color='#a45630',label='후보 → Ridge 격자' if j==0 else None)
    for dy,v in [(-.14,r.candidate_visual),(.14,r.offset_grid)]:
        ax.text(v+(1 if v>=0 else -1),j+dy,f'{v:+.1f}',va='center',ha='left' if v>=0 else 'right')
    bx.plot([r.offset_lo,r.offset_grid],[j,j],lw=4,color='#744797')
    bx.scatter(r.offset_lo,j,facecolor='white',edgecolor='#744797',zorder=3);bx.scatter(r.offset_grid,j,color='#744797',zorder=3)
    bx.text((r.offset_lo+r.offset_grid)/2,j-.12,f'({r.offset_lo:+.1f}, {r.offset_grid:+.1f}]',ha='center',va='bottom')
for p in [ax,bx]:p.axvline(0,color='gray',ls=':',zorder=0);p.set_xlabel('시간 차이 (ms)');p.set_xlim(-40,45)
ax.set_yticks(range(3),[f'#{r.id} · run{r.run}' for r in a.itertuples()]);ax.set_ylim(2.55,-.55)
ax.set_title('영상 첫 접촉부터의 두 구간');ax.legend(loc='lower right')
bx.set_title('후보 기준 연속 Ridge 오프셋의 가능 범위')
fig.savefig(out/'s05_candidate_trace.png',dpi=160)
score=pd.read_csv(out/'s05_ridge_scored.csv',usecols=['id','force'])
a=a.merge(score,on='id',validate='one_to_one')
for k in ['start','R','H']:a[k+'_force']=1000*(a[k]-a.force)
a.to_csv(out/'s05_candidate_scored.csv',index=False)
print(a[['id','candidate_visual','offset_lo','offset_grid','ridge_visual','start_force','R_force','H_force']].round(2).to_string(index=False))
