from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
art=exp/'boundary_regression_v1/artifacts'
subjects=['Subj'+s for s in ('05','06','07','08','09','10','12')]
cols=[f'{side}_{joint}_x' for side in ('left','right') for joint in ('knee','ankle','heel','foot_index')]
rows=[]; intervals=[]; timelines=[]
def segments(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return zip(edges[::2],edges[1::2])
for s in subjects:
    for run in (63,81,99):
        p=pd.read_csv(art/f'raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_frame_index','source_time_s']+cols)
        frame=p.source_frame_index.to_numpy();t=p.source_time_s.to_numpy()
        assert np.all(np.diff(frame)==1) and np.allclose(np.diff(t),1/33)
        x=p[cols].to_numpy().reshape(-1,2,4)
        dx=np.diff(x,axis=0)
        valid=np.isfinite(dx).all(axis=(1,2))
        direct=np.abs(dx).mean(axis=(1,2))
        swapped=np.abs(x[1:,::-1]-x[:-1]).mean(axis=(1,2))
        movement=dx.mean(axis=2)
        warning=valid & (movement[:,0]*movement[:,1]<0) & (direct>.03) & (swapped<.65*direct)
        timelines.append((s,run,t,frame,valid,warning))
        for i,j in segments(warning):
            intervals.append(dict(subject=s,run=run,start_frame_0=frame[i],end_frame_0=frame[j],start_video_s=t[i],end_video_s=t[j],flagged_transitions=j-i))
pd.DataFrame(intervals).to_csv(out/'video_intervals.csv',index=False)
m=pd.read_csv(art/'development_matched_strides.csv',usecols=['subject','run','side','detected_start_source_time_s'])
seq=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
m=m.iloc[seq['source_rows']]
assert len(m)==460 and np.array_equal(m.subject,seq['subjects']) and set(m.subject)==set(subjects)
for s,run,t,fr,valid,w in timelines:
    for r in m[(m.subject==s)&(m.run==run)].itertuples():
        k=np.argmin(np.abs(t-r.detected_start_source_time_s))
        a,b=max(k-6,0),min(k+6,len(t)-1)
        n=int(w[a:b].sum());v=int(valid[a:b].sum())
        status='warning' if n else ('clear' if v==12 else 'unknown')
        rows.append(dict(subject=s,run=run,side=r.side,source_row=r.Index,start_frame_0=fr[a],end_frame_0=fr[b],valid_pairs=v,flagged_pairs=n,status=status))
d=pd.DataFrame(rows)
d.to_csv(out/'stride_flags_before_scoring.csv',index=False)
assert len(d)==460 and d.source_row.is_unique
# Only now attach the archived force-based scores.
scores=pd.read_csv(out.parent/'dev_landing_delay_gate/scored.csv',usecols=['source_row','subject','run','side','Rerr','Herr'])
d=d.merge(scores,on=['subject','run','side','source_row'],validate='one_to_one')
assert len(d)==460
for model in ['R','H']:
    d[model]=d[model+'err'].abs()<=1000/33+1e-9
assert (d.R.sum(),d.H.sum())==(292,322)
d.to_csv(out/'scored.csv',index=False)
g=d.groupby(['subject','status']).agg(n=('source_row','size'),ridge=('R','sum'),hybrid=('H','sum'))
g.to_csv(out/'summary.csv')
print(g.to_string());print(g.groupby(level=1).sum());print('intervals',len(intervals))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
fig,axes=plt.subplots(2,4,figsize=(13,6.3),layout='constrained',sharey=True)
for ax,s in zip(axes.flat,subjects+['전체']):
    gs=g.loc[s] if s!='전체' else g.groupby(level=1).sum()
    for j,st in enumerate(['clear','warning','unknown']):
        if st not in gs.index:continue
        rr=gs.loc[st]
        for col,offset,color in [('ridge',-.17,'#3773a0'),('hybrid',.17,'#c15c39')]:
            val=100*rr[col]/rr.n
            ax.bar(j+offset,val,width=.31,color=color)
            ax.text(j+offset,val+2,f'{val:.0f}',ha='center',fontsize=8)
    ax.set(title=s.replace('Subj','')+' · 적중률 (%)',ylim=(0,113),xticks=range(3),xticklabels=[f'{k}\n{gs.loc[st,"n"] if st in gs.index else 0}건' for st,k in [('clear','없음'),('warning','경고'),('unknown','판독 불가')]])
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color='#3773a0',label='Ridge'),Patch(color='#c15c39',label='하이브리드')],loc='outside lower center',ncol=2)
fig.savefig(out/'rates.png',dpi=155);plt.close(fig)
fig,ax=plt.subplots(figsize=(11,8),layout='constrained')
for j,(s,run,t,fr,valid,w) in enumerate(timelines):
    ax.hlines(j,t[0],t[-1],color='#e1e4e7',lw=5)
    for mask,color in [(~valid,'#939ba5'),(w,'#b63a21')]:
        for a,b in segments(mask):ax.hlines(j,t[a],t[b],color=color,lw=6)
ax.set(yticks=range(len(timelines)),yticklabels=[f'{s[-2:]} · run{r}' for s,r,*_ in timelines],xlabel='영상 표시 시각 (초)',title='21개 개발 시험 · 주황은 역방향 튐 경고, 진회색은 좌표 누락')
ax.invert_yaxis()
fig.savefig(out/'timeline.png',dpi=140)
