from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
keys=['subject','run','oldF','newF']
p=pd.read_csv(out/'advance05_06_prescore.csv',usecols=keys+['advance'])
assert len(p)==43 and set(p.subject)=={'Subj05','Subj06'}
frames=[]
for (s,r),g in p.groupby(keys[:2]):
    z=pd.read_csv(out.parents[1]/f'experiments/boundary_regression_v1/artifacts/raw_pose/{s}_run{r}_side_10s_to_22s_mediapipe.csv',usecols=['source_frame_index','right_heel_y']).set_index('source_frame_index').right_heel_y
    frames.append(g.assign(dy=100*(z.loc[g.oldF-1].to_numpy()-z.loc[g.newF-1].to_numpy())))
p=pd.concat(frames)
assert np.isfinite(p.dy).all() and (p.dy!=0).all()
p['direction']=np.where(p.dy>0,'하강','상승')
p.to_csv(out/'advance_heel_direction_prescore.csv',index=False)
a=p.merge(pd.read_csv(out/'advance_absolute_scored.csv'),on=keys,validate='one_to_one')
assert len(a)==43
a.to_csv(out/'advance_heel_direction_scored.csv',index=False)
print(a.groupby(['direction','change']).size());print(a.groupby(['direction','status']).size())
print(a.groupby(['subject','direction','change']).size())
print(a.groupby('direction')[['old_abs','new_abs','delta']].agg(['median','mean']).round(1))
print(a[a.change=='판단 유보'][keys+['direction']])
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
for direction,g in a.groupby('direction'):
    g=g.sort_values(['subject','run','oldF']).reset_index(drop=True)
    fig,axs=plt.subplots(1,2,figsize=(13,max(4,len(g)*.32+2.1)),sharey=True,layout='constrained',gridspec_kw={'width_ratios':[1,2]})
    axs[0].barh(g.index,g.dy,color='#718eab');axs[0].set_xlabel('뒤꿈치 수직 변위 (화면 높이의 %, 아래 +)')
    ax=axs[1];ax.axvspan(0,1000/33,color='#eef3e9');ax.axvline(1000/33,color='#777',ls=':')
    for j,v in g.iterrows():
        if pd.isna(v.delta):ax.text(3,j,'같은 접지 식별 불확실',va='center',fontsize=8);continue
        c='#19796f' if v.delta<0 else '#bb573f'
        ax.plot([v.old_abs,v.new_abs],[j,j],color=c);ax.scatter(v.old_abs,j,edgecolor=c,facecolor='white',s=28);ax.scatter(v.new_abs,j,color=c,marker='D',s=28)
    axs[0].set_yticks(g.index,[f'{v.subject[-2:]} · {v.run} · F{v.oldF}→{v.newF} · {v.status}' for v in g.itertuples()],fontsize=8)
    axs[0].invert_yaxis();ax.set_xlabel('절대오차 (ms) · 원 = 기존 / 마름모 = 앞당김');ax.set_xlim(0,112)
    fig.suptitle(f'앞 후보 → 기존 후보 사이 뒤꿈치 {direction} · {len(g)}건\n초록 = 가까워짐   주황 = 멀어짐   음영 = ±1프레임 적중')
    fig.savefig(out/('advance_heel_'+('down' if direction=='하강' else 'up')+'.png'),dpi=150);plt.close(fig)
