from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
d=Path(__file__).resolve().parent
src=d.parents[1]/'experiments/twente_reference_109_baselines'
ev=pd.read_csv(src/'landing_events.csv').query("model=='twente_hybrid'").copy().reset_index(drop=True)
fr=pd.read_csv(src/'frame_predictions.csv.gz').query("model=='twente_hybrid'").copy()
assert len(ev)==109 and len(fr)==2661
keys=['subject','run','side','candidate_frame']
assert not ev.duplicated(keys).any()
fr['app']=0
ev['app_id']='';ev['app_err_ms']=np.nan;ev['grid_err_ms']=np.nan
extra=[]
for (subject,run),group in ev.groupby(['subject','run']):
    a=json.loads((d/f'{subject}_{run}.json').read_text());mapping=np.array(a['mapping'])
    # Source frame IDs are one-based in the app, zero-based in historical clip.
    mapped_t=(mapping[:,0]-1)/33
    assert np.all(np.diff(mapped_t)>0) and abs(mapped_t[0])<1e-9
    for side,g in group.groupby('side'):
        preds=[s for s in a['strides'] if s['side']==side]
        anchor=[mapped_t[round(s['start']*30)] for s in preds]
        dist=abs(g.candidate_frame.to_numpy()[:,None]/33-np.array(anchor)[None,:])
        r,c=linear_sum_assignment(np.where(dist<=.14,dist,10000)); used=set()
        for i,j in zip(r,c):
            if dist[i,j]>.14: continue
            used.add(j)
            old=g.iloc[i];s=preds[j];ix=old.name
            ev.at[ix,'app_id']=s['id']
            ev.at[ix,'app_err_ms']=1000*(10+(s['source_landing_frame']-1)/33-old.force_ic_video_s)
            grid=np.array(s['grid']);labels=np.array(s['labels'])
            ev.at[ix,'grid_err_ms']=1000*(10+grid[np.where(labels==1)[0][0]]-old.force_ic_video_s)
            mask=np.logical_and.reduce([fr[k]==old[k] for k in keys])
            t=fr.loc[mask,'native_video_time_s'].to_numpy()-10
            nearest=np.abs(t[:,None]-mapped_t).argmin(axis=1)/30
            valid=(nearest>=grid[0]-1e-8)&(nearest<=grid[-1]+1e-8)
            y=np.where(valid,labels[np.abs(nearest[:,None]-grid).argmin(axis=1)],0)
            fr.loc[mask,'app']=y
        extra.append((subject,run,side,len(preds)-len(used)))
ev.to_csv(d/'stride_details.csv',index=False)
ev[ev.app_id==''][keys+['force_ic_video_s']].to_csv(d/'missed.csv',index=False)
fr.to_csv(d/'paired_frames.csv.gz',index=False)
pd.DataFrame(extra,columns=['subject','run','side','outside_reference']).to_csv(d/'unpaired_predictions.csv',index=False)
rows=[]
for subj in ['Subj04','Subj11','합산']:
    e=ev if subj=='합산' else ev[ev.subject==subj]
    f=fr if subj=='합산' else fr[fr.subject==subj]
    for path,col,err in [('기존','prediction','signed_error_ms'),('앱','app','app_err_ms')]:
        stage=f1_score(f.truth,f[col],labels=[1,2,3,4],average=None,zero_division=0)
        hits=(e[err].abs()<=1000/33+1e-8).sum()
        rows.append([subj,path,len(e),e[err].isna().sum(),*(stage.tolist()),stage.mean(),hits,hits/len(e),sum(f[col]==0)])
scores=pd.DataFrame(rows,columns=['참가자','경로','보폭','미연결','착지','제동','추진','회복','Macro F1','적중','±1 적중률','미출력 프레임'])
scores.to_csv(d/'comparison.csv',index=False);print(scores.round(4).to_string(index=False))
print('MISSED',ev[ev.app_id==''].groupby(keys[:3]).size().to_dict(),'EXTRA',extra,'grid hits',(ev.grid_err_ms.abs()<=1000/33+1e-8).sum())
b=pd.read_csv(src/'pooled_109_landing_bands.csv')[['model','landing_frame_f1','braking','propulsion','recovery','frame_macro','event1']]
b.columns=['경로','착지','제동','추진','회복','Macro F1','±1 적중률']
b['경로']=b['경로'].map(dict(timing='시간 규칙',ridge='Ridge',random_forest='Random Forest',extra_trees='Extra Trees',twente_tcn='TCN',twente_hybrid='기존 하이브리드'))
app=scores.iloc[-1][b.columns].copy();app['경로']='30 Hz 앱'
b=pd.concat([b,app.to_frame().T],ignore_index=True).sort_values('Macro F1',ascending=False)
b.to_csv(d/'baseline_full.csv',index=False)
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,ax=plt.subplots(1,2,figsize=(13,4.6),layout='constrained')
cols=['착지','제동','추진','회복','Macro F1','±1 적중률']
for j,(idx,color) in enumerate([(4,'#718597'),(5,'#087d70')]):
    vals=scores.iloc[idx][cols].astype(float);bars=ax[0].bar(np.arange(6)+(.18 if j else -.18),vals,.36,color=color,label=scores.iloc[idx]['경로'])
    ax[0].bar_label(bars,fmt='%.2f',fontsize=8)
ax[0].set(xticks=np.arange(6),xticklabels=cols,ylim=(0,1.08),title='같은 109보폭 · 단계 및 경로별 결과');ax[0].legend()
def ranking(ax,table,title):
    bars=ax.barh(table['경로'],table['Macro F1'].astype(float),color=['#087d70' if s=='30 Hz 앱' else '#254e6b' if s=='기존 하이브리드' else '#b0bdc6' for s in table['경로']])
    ax.invert_yaxis();ax.bar_label(bars,fmt='%.3f');ax.set(xlim=(0,1),title=title,xlabel='프레임 Macro F1')
ranking(ax[1],b,'전체 비교 · 프레임 Macro F1 내림차순')
fig.savefig(d/'comparison.png',dpi=170);plt.close(fig)
cut=float(app['Macro F1']);subset=b[(b['경로']=='30 Hz 앱')|((~b['경로'].isin(['기존 하이브리드','30 Hz 앱']))&(b['Macro F1']<cut))]
subset.to_csv(d/'baseline_below_app.csv',index=False)
fig,ax=plt.subplots(figsize=(8,3),layout='constrained');ranking(ax,subset,'선별 비교 · 앱보다 낮은 기존 baseline만 포함');fig.savefig(d/'baseline_below_app.png',dpi=150)
print('lower subset:',subset['경로'].tolist())
oldcut=float(b.loc[b['경로']=='기존 하이브리드','Macro F1'].iloc[0])
oldsubset=b[(b['경로']!='30 Hz 앱')&(b['Macro F1']<=oldcut)]
oldsubset.to_csv(d/'baseline_below_frozen.csv',index=False)
fig,ax=plt.subplots(figsize=(8,3.2),layout='constrained')
ranking(ax,oldsubset,'선별 비교 · 기존 하이브리드보다 Macro F1이 낮은 baseline')
fig.savefig(d/'baseline_below_frozen.png',dpi=160)
for (s,r),g in ev.groupby(['subject','run']):
    print(s,r,len(g),[(int((g[c].abs()<=1000/33+1e-8).sum()),round(g[c].median(),1)) for c in ['signed_error_ms','grid_err_ms','app_err_ms']])
print(fr[fr.app==0].groupby('subject').size())
print(b.round(3).to_string(index=False))
