from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import spearmanr
out=Path(__file__).resolve().parent
s=pd.read_csv(out/'frozen_reference_stride_details.csv').query("subject=='Subj11' and one_frame_early").copy()
assert len(s)==6
for run,g in s.groupby('run'):
    p=pd.read_csv(out.parent/f'landing_gate_hybrid_v1/artifacts/raw_pose/Subj11_run{run}_side_10s_to_22s_mediapipe.csv')
    for k,v in g.iterrows():
        i=v.candidate_frame
        assert np.isclose(p.at[i,'source_time_s']-p.at[i-1,'source_time_s'],1/33)
        assert np.isclose(v.toe_down_pct_height,100*(p.at[i,v.side+'_foot_index_y']-p.at[i-1,v.side+'_foot_index_y']))
        for col,j in [('old',i),('early',i-1)]:
            s.loc[k,col+'_frame']=int(p.at[j,'source_frame_index'])+1
            s.loc[k,col+'_ms']=1000*(p.at[j,'source_time_s']-v.force_ic_video_s)
for col in ['old','early']:
    s[col+'_abs']=s[col+'_ms'].abs()
    s[col+'_hit']=s[col+'_abs']<=1000/33+1e-9
s['gain']=s.old_abs-s.early_abs
s=s.sort_values('toe_down_pct_height').reset_index(drop=True)
cols=['run','side','old_frame','early_frame','toe_down_pct_height','old_ms','early_ms','old_abs','early_abs','old_hit','early_hit','gain']
s[cols].to_csv(out/'subject11_six_peaks.csv',index=False)
print(s[cols].round(4).to_string(index=False));print(s[['old_abs','early_abs','gain']].mean());print(spearmanr(s.toe_down_pct_height,s.gain))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,(ax,bx)=plt.subplots(1,2,figsize=(11.8,4.6),layout='constrained')
for i,r in s.iterrows():
    ax.plot([r.old_abs,r.early_abs],[i,i],color='#b8c1c6',zorder=1)
ax.scatter(s.old_abs,s.index,label='기존 후보',c='#5d628e');ax.scatter(s.early_abs,s.index,label='전방 후보',c='#b65123')
ax.axvline(1000/33,color='black',ls=':',label='±1프레임 한계')
ax.set_yticks(s.index,[f"run{r.run} {'왼발' if r.side=='left' else '오른발'} F{int(r.old_frame)} · {r.toe_down_pct_height:+.2f}%" for r in s.itertuples()]);ax.invert_yaxis();ax.legend(fontsize=8);ax.set_xlabel('힘판 대비 절대오차 (ms)')
bx.axhline(0,color='gray',lw=.8);bx.scatter(s.toe_down_pct_height,s.gain,c='#22746d')
for r in s.itertuples(): bx.annotate(f'F{int(r.old_frame)}',(r.toe_down_pct_height,r.gain),xytext=(0,6 if r.Index%2==0 else -13),textcoords='offset points',ha='center',fontsize=8)
bx.margins(y=.25,x=.16);bx.set(xlabel='발끝 수직 이동 (화면 높이 %, 아래 +)',ylabel='앞당긴 뒤 절대오차 감소량 (ms, 개선 +)')
fig.suptitle('Twente 11번 · 한 프레임 앞선 전방 후보가 있는 6보폭')
fig.savefig(out/'subject11_six_peaks.png',dpi=160)
