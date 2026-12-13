from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
src=out.parent
warn=src.parent/'dev_pose_warning'
keys=['subject','run','side','source_row']
p=pd.read_csv(src/'directions_prescore.csv',usecols=keys+['H','R'])
assert len(p)==460 and p.source_row.is_unique and set(p.subject)=={'Subj'+v for v in ['05','06','07','08','09','10','12']}
w=pd.read_csv(warn/'video_intervals.csv')
mid={}
for k,g in w.groupby(['subject','run']):
    all_times=[]
    for r in g.itertuples():
        t=np.linspace(r.start_video_s,r.end_video_s,r.flagged_transitions+1)
        all_times.extend((t[1:]+t[:-1])/2)
    mid[k]=np.array(all_times)
flags=[]
for r in p.itertuples():
    t=mid.get((r.subject,r.run),np.array([]))
    flags.append(r.H<r.R and ((t>=r.H-1e-9)&(t<=r.R+1e-9)).any())
p['switch']=flags
p['chosen']=np.where(p.switch,p.R,p.H)
p.to_csv(out/'prescore.csv',index=False)
q=p.merge(pd.read_csv(src/'strides_scored.csv',usecols=keys+['Rerr','Herr']),on=keys,validate='one_to_one')
assert len(q)==len(p)
q['old']=q.Herr.abs()<=1000/33+1e-9
q['new']=np.abs(np.where(q.switch,q.Rerr,q.Herr))<=1000/33+1e-9
q['gain']=q.new & ~q.old
q['loss']=~q.new & q.old
assert q.old.sum()==322
q.to_csv(out/'scored.csv',index=False)
s=q.groupby(['subject','side'])[['switch','old','new','gain','loss']].sum()
s['n']=q.groupby(['subject','side']).size()
s.to_csv(out/'summary.csv');print(s.to_string());print(s.sum())
print(q[q.source_row.isin([167,171,173,175,346,352])][['source_row','switch','old','new']].to_string(index=False))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
fig,axes=plt.subplots(1,2,figsize=(11,5.7),layout='constrained',sharey=True)
for ax,(side,label) in zip(axes,[('left','왼발'),('right','오른발')]):
    g=s.xs(side,level='side');x=np.arange(len(g))
    for k,off,col,name in [('gain',-.18,'#198269','추가 적중'),('loss',.18,'#b45137','새로 놓침')]:
        bars=ax.bar(x+off,g[k],width=.34,color=col,label=name);ax.bar_label(bars,padding=3)
    ax.set(xticks=x,xticklabels=[f'{i[-2:]}\n({v})' for i,v in g.switch.items()],xlabel='참가자 (Ridge로 전환한 보폭 수)',title=label,ylim=(0,max(s.gain.max(),s.loss.max())+1.5))
axes[0].set_ylabel('기존 하이브리드 대비 보폭 수')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
fig.suptitle('앞당긴 구간 안에 교환 경고가 있을 때만 Ridge 선택 · 착지 ±1프레임')
fig.savefig(out/'by_foot.png',dpi=155)
