"""Score two frozen app paths on the same native video frames and reference strides."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

out = Path(__file__).resolve().parent
src = out.parents[1] / 'experiments/boundary_regression_v1/artifacts/development_matched_strides.csv'
ref = pd.read_csv(src)
subjects = ['Subj'+s for s in ('05','06','07','08','09','10','12')]
assert set(ref.subject)==set(subjects) and len(ref)==460
native = np.arange(396)/33
limit = 1000/33 + 1e-7
rows, frames, extras = [], [], []
for (subject,run), trial in ref.groupby(['subject','run']):
    for rate in (33,30):
        clip=json.loads((out/f'{subject[-2:]}_{run}_{rate}.json').read_text())
        source=(np.array(clip['mapping'])[:,0]-1)/33
        assert len(source)==12*rate
        app_native=abs(native[:,None]-source).argmin(axis=1)/rate
        for side, group in trial.groupby('side'):
            strides=[s for s in clip['strides'] if s['side']==side]
            dist=abs((group.detected_start_source_time_s.to_numpy()[:,None]-10) -
                     np.array([s['anchor'] for s in strides])[None,:])
            ii,jj=linear_sum_assignment(np.where(dist<=.140,dist,10000))
            matches={group.index[i]:strides[j] for i,j in zip(ii,jj) if dist[i,j]<=.140}
            extras.append((subject,run,side,rate,len(strides)-len(matches)))
            for ix,r in group.iterrows():
                a=r.detected_start_source_time_s-10
                ic=a+r.target_ic_offset_s
                cut=np.array([ic,ic+.030,a+r.target_propulsion_offset_s,a+r.target_recovery_offset_s,a+r.target_next_ic_offset_s])
                assert np.diff(cut).min()>0
                mask=(native>=cut[0])&(native<cut[-1])&(native>=a-.12-1e-8)&(native<=a+r.detected_stride_duration_s+1e-8)
                truth=np.searchsorted(cut,native[mask],side='right')
                assert len(truth)>0 and min(truth)>=1 and max(truth)<=4
                pred=np.zeros(len(truth),dtype=int)
                record=dict(subject=subject,run=run,side=side,row=ix,rate=rate,matched=ix in matches,
                            candidate_ms=np.nan,hybrid_ms=np.nan,screen_ms=np.nan)
                if ix in matches:
                    s=matches[ix]; grid=np.array(s['grid']); labels=np.array(s['labels'])
                    t=app_native[mask]; valid=(t>=grid[0]-1e-8)&(t<=grid[-1]+1e-8)
                    pred[valid]=labels[abs(t[valid,None]-grid).argmin(axis=1)]
                    record['candidate_ms']=1000*(s['anchor']-ic)
                    record['hybrid_ms']=1000*(grid[np.flatnonzero(labels==1)[0]]-ic)
                    if s['frame'] is not None: record['screen_ms']=1000*((s['frame']-1)/33-ic)
                rows.append(record)
                frames.append(pd.DataFrame(dict(row=ix,subject=subject,rate=rate,frame=np.flatnonzero(mask)+1,truth=truth,pred=pred)))
events=pd.DataFrame(rows)
fr=pd.concat(frames,ignore_index=True)
assert not fr.duplicated(['row','rate','frame']).any()
assert fr.groupby('rate').size().nunique()==1
common=events.groupby('row').matched.all()
events['common']=events.row.map(common); fr['common']=fr.row.map(common)
events.to_csv(out/'stride_events.csv',index=False)
pd.DataFrame(extras,columns=['subject','run','side','rate','unpaired_app_strides']).to_csv(out/'extra.csv',index=False)
fr.to_csv(out/'native_frames.csv.gz',index=False)
metrics=[]; diag=[]
for scope in ('all','paired'):
    for subject in subjects+['합산']:
        for rate in (33,30):
            e=events[events.rate==rate]; f=fr[fr.rate==rate]
            if subject!='합산': e=e[e.subject==subject];f=f[f.subject==subject]
            if scope=='paired': e=e[e.common]; f=f[f.common]
            scores=f1_score(f.truth,f.pred,labels=[1,2,3,4],average=None,zero_division=0)
            hits=int((e.screen_ms.abs()<=limit).sum())
            metrics.append([scope,subject,rate,len(e),len(f),*scores,scores.mean(),hits,hits/len(e),int((~e.matched).sum()),(f.pred==0).sum()])
            for stage in ('candidate','hybrid','screen'):
                err=e[stage+'_ms']; prev={'hybrid':'candidate','screen':'hybrid'}.get(stage)
                delta=err-e[prev+'_ms'] if prev else err*np.nan
                hit=err.abs()<=limit
                old=e[prev+'_ms'].abs()<=limit if prev else hit
                diag.append([scope,subject,rate,stage,len(e),err.count(),err.median(),err.mean(),err.abs().mean(),hit.sum(),
                             delta.median(),delta.mean(),(hit&~old).sum(),(~hit&old).sum()])
metrics=pd.DataFrame(metrics,columns=['scope','subject','rate','strides','native_frames','착지','제동','추진','회복','Macro F1','hits','hit_rate','missed','no_output_frames'])
diag=pd.DataFrame(diag,columns=['scope','subject','rate','stage','strides','outputs','median_ms','mean_ms','mae','hits','median_move_ms','mean_move_ms','gained','lost'])
metrics.to_csv(out/'metrics.csv',index=False); diag.to_csv(out/'stages.csv',index=False)
plt.rcParams['font.family']=FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
palette={33:'#185a77',30:'#c95720'}
names=[s[-2:] for s in subjects]; x=np.arange(7)
for scope,title in [('all','기준 460보폭 전체'),('paired',f'두 경로 모두 검출한 {common.sum()}보폭')]:
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained',sharex=True,sharey=True)
    for ax,col in zip(axes.flat,['착지','제동','추진','회복','Macro F1','hit_rate']):
        for rate in (33,30):
            z=metrics.query('scope==@scope and rate==@rate').set_index('subject').loc[subjects]
            ax.plot(x,z[col],marker='o' if rate==33 else 's',color=palette[rate],label=f'{rate} Hz',lw=1.8)
        ax.set(xticks=x,xticklabels=names,ylim=(-.02,1.04),title='착지 화면 ±1프레임 적중률' if col=='hit_rate' else col+(' F1' if col!='Macro F1' else ''),xlabel='참가자')
        ax.grid(axis='y',alpha=.2)
    axes[0,0].legend();fig.suptitle(f'Twente 개발군 · {title}',fontsize=15)
    fig.savefig(out/f'performance_{scope}.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for ax,stage,lab in zip(axes.flat,['candidate','hybrid','screen',None],['보폭 시작 후보','혼합·디코딩 착지','화면에 표시한 착지','기준 보폭 중 미연결']):
    for rate,dx in [(33,-.18),(30,.18)]:
        if stage:
            z=diag.query('scope=="paired" and rate==@rate and stage==@stage').set_index('subject').loc[subjects]
            vals=z.median_ms
        else: vals=metrics.query('scope=="all" and rate==@rate').set_index('subject').loc[subjects].missed
        bars=ax.bar(x+dx,vals,.34,color=palette[rate],label=f'{rate} Hz')
        if not stage: ax.bar_label(bars,fontsize=8)
    ax.set(xticks=x,xticklabels=names,title=lab,ylabel='부호 오차 중앙값 (ms)' if stage else '보폭 수')
    if stage: ax.set_ylim(min(-10,diag.query('scope=="paired"').median_ms.min()-5),max(10,diag.query('scope=="paired"').median_ms.max()+5))
    ax.axhline(0,lw=.8,color='#47545c');ax.grid(axis='y',alpha=.15)
axes[0,0].legend();fig.suptitle('착지 오차 발생 위치 · 양수는 힘판보다 늦음',fontsize=15)
fig.savefig(out/'landing_and_misses.png',dpi=160);plt.close(fig)
print(metrics.query('subject=="합산"').round(4).to_string(index=False))
print(diag.query('scope=="paired" and subject=="합산"').round(2).to_string(index=False))
# A within-stride contrast shows changes that cancel in the signed average.
pair=events.loc[events.common].pivot(index=['subject','run','side','row'],columns='rate',values=['candidate_ms','hybrid_ms','screen_ms'])
assert len(pair)==common.sum()
dr=[]
for subj in subjects+['합산']:
    g=pair if subj=='합산' else pair.loc[[subj]]
    for key in ('candidate_ms','hybrid_ms','screen_ms'):
        v=g[key][30]-g[key][33]; better=g[key][30].abs()<=limit; old=g[key][33].abs()<=limit
        dr.append([subj,key,len(g),v.mean(),v.median(),v.abs().median(),(better&~old).sum(),(~better&old).sum(),(better&old).sum()])
pd.DataFrame(dr,columns=['subject','stage','paired','mean_30_minus_33_ms','median_30_minus_33_ms','median_absolute_difference_ms','gained_at_30','lost_at_30','both_hit']).to_csv(out/'rate_changes.csv',index=False)
fig,axs=plt.subplots(2,4,figsize=(13.4,6.3),layout='constrained',sharex=True,sharey=True)
order=['candidate','hybrid','screen']
for ax,subj in zip(axs.flat,subjects+['합산']):
    for rate,off in ((33,-.045),(30,.045)):
        g=diag.query('scope=="paired" and rate==@rate and subject==@subj').set_index('stage').loc[order]
        xx=np.arange(3)+off
        ax.plot(xx,g.hits/g.strides,marker='o' if rate==33 else 's',lw=2,label=f'{rate} Hz',color=palette[rate])
    ax.set(title=f'{subj.replace("Subj","참가자 ")} · {g.strides.iloc[0]}보폭',xticks=range(3),xticklabels=['후보','혼합','화면'],ylim=(-.01,1.02))
    ax.tick_params(labelbottom=True);ax.grid(axis='y',alpha=.2)
axs[0,0].legend();fig.suptitle('같은 보폭에서 착지 ±1프레임 적중률이 변하는 단계',fontsize=15)
fig.savefig(out/'landing_hit_path.png',dpi=160);plt.close(fig)
# Display-only check: project the identical decoded timestamp straight onto the source AVI.
# It does not change the product predictions or the benchmark scores above.
check=events.loc[events.common].copy()
rr=ref.loc[check.row]
ic=rr.detected_start_source_time_s.to_numpy()-10+rr.target_ic_offset_s.to_numpy()
decoded=ic+check.hybrid_ms.to_numpy()/1000
check['direct_native_ms']=1000*(np.rint(33*decoded)/33-ic)
check['screen_hit']=check.screen_ms.abs()<=limit
check['direct_hit']=check.direct_native_ms.abs()<=limit
for rate,g in check.groupby('rate'):
    print('display control:',rate,'actual screen',g.screen_hit.sum(),'direct source frame',g.direct_hit.sum(),
          'difference in chosen frames',((g.screen_ms-g.direct_native_ms).abs()>1).sum(),
          'display-only corrections and losses',(g.direct_hit&~g.screen_hit).sum(),(g.screen_hit&~g.direct_hit).sum())
check[['subject','run','side','row','rate','screen_ms','direct_native_ms','screen_hit','direct_hit']].to_csv(out/'display_control.csv',index=False)
