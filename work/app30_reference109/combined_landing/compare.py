"""Replay time-rule landing on fixed 30 Hz app candidates, retaining hybrid phases 2–4."""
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
ev=pd.read_csv(d/'stride_details.csv')
fr=pd.read_csv(d/'paired_frames.csv.gz')
baseline=pd.read_csv(d/'timing_same_path/scores.csv').query('tolerance_clock==33 and frames==1').copy()
assert len(fr)==2661 and len(ev)==109 and ev.app_id.isna().sum()==1
ev['landing_ms']=np.nan
ev['frames_before_braking']=np.nan
for (sub,run),group in ev.groupby(['subject','run']):
    payload=json.loads((d/f'{sub}_{run}.json').read_text())
    stride={s['id']:s for s in payload['strides']}
    mapped=(np.asarray(payload['mapping'])[:,0]-1)/33
    locations=[{} for _ in mapped]
    for r in group.dropna(subset=['app_id']).itertuples():
        s=stride[r.app_id];assert s['side']==r.side
        grid=np.array(s['grid'])
        duration=round((grid[-1]-s['start'])*30)/30
        features=pd.DataFrame([dict(run=run,detected_stride_duration_s=duration)])
        bounds=base.br.baseline_predict(train,features)
        y=base.decode_probabilities(base.boundary_probabilities(features,bounds,len(grid)))[0]
        ix=representatives(grid,30,locations,base.transition_indices(y))[1]
        # Compare on the same 30 Hz grid. Braking starts at first frame on/after decoded boundary.
        t2=grid[base.transition_indices(np.array(s['labels']))[2]]
        ev.at[r.Index,'frames_before_braking']=int(np.ceil(t2*30-1e-9))-ix
        ev.at[r.Index,'landing_ms']=1000*(10+mapped[ix]-r.force_ic_video_s)
rows=[]
for sub in ['Subj04','Subj11','합산']:
    e=ev if sub=='합산' else ev[ev.subject==sub]
    f=fr if sub=='합산' else fr[fr.subject==sub]
    p=baseline[baseline.subject==sub].set_index('model')
    tp=(e.landing_ms.abs()<=1000/33+1e-8).sum()
    n=e.landing_ms.count()
    lf=2*tp/(n+len(e))
    phase=f1_score(f.truth,f.app,labels=[1,2,3,4],average=None,zero_division=0)[1:]
    np.testing.assert_allclose([tp,lf],p.loc['시간 규칙',['tp','landing_f1']].astype(float))
    np.testing.assert_allclose(phase,p.loc['하이브리드',['braking','propulsion','recovery']].astype(float))
    for model in ['시간 규칙','하이브리드','착지만 시간 규칙']:
        if model in p.index:
            v=p.loc[model]
            rows.append([sub,model,len(e),int(v.tp),int(v.fp),int(v.fn),v.landing_f1,v.braking,v.propulsion,v.recovery,v.mixed])
        else:rows.append([sub,model,len(e),tp,n-tp,len(e)-tp,lf,*phase,np.mean([lf,*phase])])
    print(sub,'order:',(e.frames_before_braking>0).sum(),(e.frames_before_braking==0).sum(),(e.frames_before_braking<0).sum(),len(e)-n)
table=pd.DataFrame(rows,columns=['subject','model','strides','tp','fp','fn','landing','braking','propulsion','recovery','mixed'])
print(table.round(4).to_string(index=False))
table.to_csv(out/'scores.csv',index=False)
ev[['subject','run','side','candidate_frame','app_id','landing_ms','frames_before_braking']].to_csv(out/'stride_check.csv',index=False)
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
x=np.arange(3)
for ax,col,title in zip(axes,['landing','mixed'],['착지 이벤트 F1 (±30.3 ms)','4단계 혼합 평균']):
    for i,(model,color) in enumerate([('시간 규칙','#536e8a'),('하이브리드','#478d82'),('착지만 시간 규칙','#c36829')]):
        z=table[table.model==model].set_index('subject').loc[['Subj04','Subj11','합산']]
        bars=ax.bar(x+(i-1)*.255,z[col],.245,color=color,label=model)
        ax.bar_label(bars,fmt='%.4f',padding=3,fontsize=9)
    ax.set(xticks=x,xticklabels=['04번 · 59보폭','11번 · 50보폭','합산 · 109보폭'],ylim=(0,1.02),title=title)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
fig.suptitle('Twente 테스트 04·11 | 같은 앱 30 Hz 보폭 후보 · 미검출 1보폭 포함')
fig.savefig(out/'participant_and_pooled.png',dpi=170);plt.close(fig);Image.open(out/'participant_and_pooled.png').verify()
