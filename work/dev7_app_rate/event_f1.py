"""Saved development predictions only. Tolerance is one original AVI frame for both rates."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

base=Path(__file__).resolve().parent
out=base/'landing_event_1f'
out.mkdir(exist_ok=True)
subjects=['Subj'+i for i in ('05','06','07','08','09','10','12')]
keys=['subject','run','side']
audit=base.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1'
truth=pd.read_csv(audit/'private_development_contacts.csv')
mask=pd.read_csv(audit/'private_excluded_frames.csv')
ref=pd.read_csv(base.parents[1]/'experiments/boundary_regression_v1/artifacts/development_matched_strides.csv')
ev=pd.read_csv(base/'stride_events.csv')
prior=pd.read_csv(base/'metrics.csv').query("scope=='all'")
assert set(truth.subject)==set(ref.subject)==set(subjects) and len(truth)==647 and len(ref)==460
ref['onset']=ref.detected_start_source_time_s+ref.target_ic_offset_s
tol=1/33+1e-9
def counts(target,pred):
    dist=np.abs(np.asarray(pred)[:,None]-np.asarray(target)[None,:])
    p,t=linear_sum_assignment(np.where(dist<=tol,dist,1e5))
    tp=int((dist[p,t]<=tol).sum())
    return tp,len(pred)-tp,len(target)-tp
rows=[]
for (sub,run,side), tr in truth.groupby(keys):
    g=ref[(ref.subject==sub)&(ref.run==run)&(ref.side==side)]
    excluded=mask[(mask.subject==sub)&(mask.run==run)].window_index_0based.to_numpy()
    for hz in (33,30):
        loc=ev[(ev.subject==sub)&(ev.run==run)&(ev.side==side)&(ev.rate==hz)].set_index('row').loc[g.index]
        clip=json.loads((base/f'{sub[-2:]}_{run}_{hz}.json').read_text())
        for mode in ('hybrid','screen'):
            err=loc[mode+'_ms'].to_numpy()/1000
            conditioned=(g.onset.to_numpy()+err)[np.isfinite(err)]
            rows.append((sub,run,side,hz,mode,'460',*counts(g.onset,conditioned)))
            # Audit mask is defined on original camera frames, independently of predictions.
            pred=[]
            for event in clip['strides']:
                if event['side']!=side: continue
                if mode=='hybrid':
                    t=event['grid'][np.flatnonzero(np.asarray(event['labels'])==1)[0]]
                else:
                    if event['frame'] is None: continue
                    t=(event['frame']-1)/33
                if round(t*33) not in excluded: pred.append(10+t)
            rows.append((sub,run,side,hz,mode,'647',*counts(tr.video_clock_s,pred)))
raw=pd.DataFrame(rows,columns=[*keys,'rate','output','scope','TP','FP','FN'])
groups=['scope','output','rate']
c=['TP','FP','FN']
by=raw.groupby([*groups,'subject'])[c].sum().reset_index()
pooled=raw.groupby(groups)[c].sum().reset_index().assign(subject='합산')
tab=pd.concat([by,pooled],ignore_index=True)
tab['precision']=tab.TP/(tab.TP+tab.FP)
tab['recall']=tab.TP/(tab.TP+tab.FN)
tab['landing_event_f1']=2*tab.TP/(2*tab.TP+tab.FP+tab.FN)
assert set(tab.loc[tab.subject=='합산','TP']+tab.loc[tab.subject=='합산','FN'])=={460,647}
tab=tab.merge(prior[['subject','rate','제동','추진','회복','Macro F1']],on=['subject','rate'],validate='many_to_one')
cols=['landing_event_f1','제동','추진','회복']
tab['mixed']=tab[cols].mean(axis=1)
tab.loc[tab.scope=='647',['제동','추진','회복','Macro F1','mixed']]=np.nan
tab.to_csv(out/'scores.csv',index=False);raw.to_csv(out/'counts_by_trial_and_foot.csv',index=False)
print(tab.query('subject=="합산"').round(4).to_string(index=False))
print(tab.query('scope=="460" and output=="screen"')[['subject','rate','landing_event_f1','mixed']].round(4).to_string(index=False))
plt.rcParams['font.family']=FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
colors=['#185a77','#c95720']; order=subjects+['합산']; names=[s.replace('Subj','') for s in order]
xx=np.arange(len(order))
fig,axs=plt.subplots(2,3,figsize=(13.4,7.8),layout='constrained',sharex=True)
panels=[('460',n,t) for n,t in zip(cols+['mixed'],['착지 이벤트 F1 · ±1프레임','제동 프레임 F1','추진 프레임 F1','회복 프레임 F1','4단계 혼합 평균'])]+[('647','landing_event_f1','전체 647접지 · 착지 이벤트 F1')]
for ax,(scope,col,title) in zip(axs.flat,panels):
    for hz,co,mark in zip((33,30),colors,('o','s')):
        z=tab.query('scope==@scope and output=="screen" and rate==@hz').set_index('subject').loc[order]
        ax.plot(xx[:7],z[col].iloc[:7],color=co,marker=mark,label=f'{hz} Hz')
        ax.scatter(xx[-1],z[col].iloc[-1],marker=mark,color=co)
    ax.axvline(6.55,color='#ccc',lw=1);ax.set(title=title,ylim=(0,1.03),xticks=xx,xticklabels=names)
    ax.grid(axis='y',alpha=.18);ax.tick_params(labelbottom=True)
axs[0,0].legend();fig.suptitle('Twente 개발군 · 앱 화면 착지 기준 | 앞 다섯 패널은 같은 460보폭',fontsize=15)
fig.savefig(out/'participant_scores.png',dpi=170);plt.close(fig)
