"""Replay the frozen timing rule and hybrid on identical archived app stride grids."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from PIL import Image
out=Path(__file__).resolve().parent
d=out.parent
root=d.parents[1]
sys.path.insert(0,str(root.parents[1]/'runscope-mobile-analysis/mobile'))
from frozen import base
from checklist import representatives

train=pd.read_csv(root/'experiments/boundary_regression_v1/artifacts/development_matched_strides.csv')
assert set(train.subject)=={'Subj05','Subj06','Subj07','Subj08','Subj09','Subj10','Subj12'}
events=pd.read_csv(d/'stride_details.csv')
frames=pd.read_csv(d/'paired_frames.csv.gz')
assert len(events)==109 and len(frames)==2661 and events.app_id.isna().sum()==1
assert not events.duplicated(['subject','run','side','candidate_frame']).any()
events['timing_ms']=np.nan
frames['timing']=0
for (subject,run),group in events.groupby(['subject','run']):
    clip=json.loads((d/f'{subject}_{run}.json').read_text())
    by_id={s['id']:s for s in clip['strides']}
    mapped=(np.asarray(clip['mapping'])[:,0]-1)/33
    # The first-phase representative uses only grid time and frame count, not joint angles.
    blank_points=[{} for _ in mapped]
    for r in group.dropna(subset=['app_id']).itertuples():
        s=by_id[r.app_id]; assert s['side']==r.side
        grid=np.asarray(s['grid']); duration=round((grid[-1]-s['start'])*30)/30
        assert np.allclose(grid,s['start']+np.linspace(-.12,duration,64),rtol=0,atol=1e-12)
        tab=pd.DataFrame([dict(run=run,detected_stride_duration_s=duration)])
        bounds=base.br.baseline_predict(train,tab)
        timing=base.decode_probabilities(base.boundary_probabilities(tab,bounds,64))[0]
        selected=(frames.subject==subject)&(frames.run==run)&(frames.side==r.side)&(frames.candidate_frame==r.candidate_frame)
        t=frames.loc[selected,'native_video_time_s'].to_numpy()-10
        tt=np.abs(t[:,None]-mapped).argmin(axis=1)/30
        valid=(tt>=grid[0]-1e-8)&(tt<=grid[-1]+1e-8)
        indices=np.abs(tt[:,None]-grid).argmin(axis=1)
        for mode,y in [('timing',timing),('hybrid',np.asarray(s['labels']))]:
            idx=representatives(grid,30,blank_points,base.transition_indices(y))[1]
            err=1000*(10+mapped[idx]-r.force_ic_video_s)
            pred=np.where(valid,y[indices],0)
            if mode=='timing':
                events.at[r.Index,'timing_ms']=err
                frames.loc[selected,'timing']=pred
            else:
                assert np.isclose(err,r.app_err_ms) and np.array_equal(pred,frames.loc[selected,'app'])
summary=[]
for subject in ['Subj04','Subj11','합산']:
    e=events if subject=='합산' else events[events.subject==subject]
    f=frames if subject=='합산' else frames[frames.subject==subject]
    for kind,err,col in [('시간 규칙','timing_ms','timing'),('하이브리드','app_err_ms','app')]:
        stages=f1_score(f.truth,f[col],labels=[1,2,3,4],average=None)
        for hz in (33,30,60):
            for n in (1,2):
                tp=int((e[err].abs()<=1000*n/hz+1e-8).sum())
                pred=e[err].count();truth=len(e)
                event=2*tp/(pred+truth)
                summary.append([subject,kind,hz,n,1000*n/hz,truth,tp,pred-tp,truth-tp,event,*stages[1:],np.mean([event,*stages[1:]])])
z=pd.DataFrame(summary,columns=['subject','model','tolerance_clock','frames','ms','truth','tp','fp','fn','landing_f1','braking','propulsion','recovery','mixed'])
z.to_csv(out/'scores.csv',index=False)
total=z.query('subject=="합산"')
print(total[['model','tolerance_clock','frames','tp','fp','fn','landing_f1','mixed']].round(4).to_string(index=False))
print(z.query('subject!="합산" and tolerance_clock==33')[['subject','model','frames','tp','landing_f1','mixed']].round(4).to_string(index=False))
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,axs=plt.subplots(1,2,figsize=(10.8,4.3),layout='constrained')
for ax,col,title in zip(axs,['landing_f1','mixed'],['착지 이벤트 F1','4단계 혼합 평균']):
    for i,(m,c) in enumerate([('시간 규칙','#476c8d'),('하이브리드','#097970')]):
        v=total.query('model==@m and tolerance_clock==33').sort_values('frames')
        bars=ax.bar(np.arange(2)+(i-.5)*.35,v[col],.34,color=c,label=m);ax.bar_label(bars,fmt='%.4f',padding=2)
    ax.set(xticks=[0,1],xticklabels=['주 평가 ±1 (30.3 ms)','보조 평가 ±2 (60.6 ms)'],ylim=(0,1.02),title=title)
    ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
axs[0].legend(loc='upper left');fig.suptitle('04·11 테스트 109보폭 | 동일한 앱 30 Hz 경로 · 원본 33 Hz 기준 채점')
fig.savefig(out/'comparison.png',dpi=165);plt.close(fig);Image.open(out/'comparison.png').verify()
