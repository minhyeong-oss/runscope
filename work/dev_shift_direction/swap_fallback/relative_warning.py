from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
d=pd.read_csv(out/'prescore.csv').query('switch').merge(pd.read_csv(out/'review8/prescore_timing.csv'),on=['source_row','subject','run'],validate='one_to_one')
assert len(d)==13 and d.source_row.is_unique and set(d.subject)<=set('Subj'+s for s in ('05','06','07','08','09','10','12'))
for (s,run),g in d.groupby(['subject','run']):
    pose=pd.read_csv(out.parents[2]/f'experiments/boundary_regression_v1/artifacts/raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_frame_index','source_time_s']).set_index('source_frame_index').source_time_s
    for r in g.itertuples():
        a,b=pose.loc[[r.F1-1,r.F2-1]].to_numpy()
        assert r.F2==r.F1+1 and np.isclose(((a+b)/2-r.H)*1000,r.after_H)
        d.loc[r.Index,['start_pct','mid_pct','end_pct']]=(np.array([a,(a+b)/2,b])-r.H)*100/(r.R-r.H)
assert d.mid_pct.between(0,100).all()
d.to_csv(out/'warning_position_prescore.csv',index=False)
d=d.merge(pd.read_csv(out/'scored.csv',usecols=['source_row','old','new']),on='source_row',validate='one_to_one')
d['group']=np.select([~d.old&d.new,d.old&~d.new],['복구','손실'],default='그대로')
assert d.group.value_counts().to_dict()=={'복구':5,'그대로':5,'손실':3}
d.to_csv(out/'warning_position_scored.csv',index=False)
print(d[['source_row','group','old','new','start_pct','mid_pct','end_pct']].round(2).to_string(index=False))
print(d.groupby('group').mid_pct.agg(['min','median','max']))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,height_ratios=[5,3,5],layout='constrained')
for ax,(grp,c) in zip(axes,[('복구','#187665'),('손실','#bb5037'),('그대로','#43688b')]):
    g=d[d.group==grp].sort_values('mid_pct')
    y=np.arange(len(g))
    ax.axvspan(0,100,color='#eef2f2')
    for x in (0,100):ax.axvline(x,color='#667',lw=.9,ls='--')
    ax.hlines(y,g.start_pct,g.end_pct,color=c,lw=2)
    ax.scatter(g.mid_pct,y,c=c,s=36,zorder=3)
    for j,r in enumerate(g.itertuples()):ax.text(r.mid_pct,j-.16,f'{r.mid_pct:.1f}%',ha='center',va='bottom',fontsize=8)
    ax.set(yticks=y,yticklabels=[f'{r.subject[-2:]} · #{r.source_row}'+((' · 계속 적중' if r.old else ' · 계속 실패') if grp=='그대로' else '') for r in g.itertuples()],ylim=(len(g)-.45,-.62),title=grp+f' ({len(g)}보폭)')
axes[-1].set_xlabel('두 예측 사이의 상대 위치 (%) · 0 = 하이브리드, 100 = Ridge')
fig.suptitle('경고 위치 · 점은 중점, 가로선은 연속 두 영상 프레임 사이의 관측 구간')
fig.savefig(out/'warning_position_13.png',dpi=155)
