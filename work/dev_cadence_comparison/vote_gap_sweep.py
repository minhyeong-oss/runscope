from pathlib import Path
import sys
import pandas as pd,numpy as np
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
votes=pd.read_csv(out/'multi_open_votes.csv')
tracks=pd.read_csv(out/'dev_bilateral_assignments.csv')
subjects=['Subj'+x for x in ['05','06','07','08','09','10','12']]
assert set(votes.subject)==set(subjects)
thresholds=range(0,int((votes.swap-votes.keep).abs().max())+2)
pred=[]
for (sub,run),v in votes.groupby(['subject','run']):
    pose=pd.read_csv(br.POSE_ROOT/f'{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
    track=tracks.query('subject==@sub and run==@run')
    f=pose.source_frame_index.to_numpy()+1
    cont=track.continuous.to_numpy(bool)
    assert np.array_equal(track.frame,f)
    at=np.searchsorted(v.frame,f,side='right')-1
    valid=at>=0
    k=at.clip(min=0)
    gap=(v.swap-v.keep).to_numpy()[k]
    anchorcont=cont[np.searchsorted(f,v.frame)][k]
    multi=np.where(valid,(gap>0)^anchorcont^cont,cont)
    swapped=pose.copy()
    for j in ['knee','ankle','heel','foot_index']:
        for a in ['x','y','z','visibility']:
            cols=[side+'_'+j+'_'+a for side in ['left','right']]
            swapped[cols]=pose[cols[::-1]].to_numpy()
    cache={}
    for t in thresholds:
        mask=multi if t==0 else (multi&valid&(abs(gap)>=t))
        sig=mask.tobytes()
        if sig not in cache:
            q=pose.copy();q.loc[mask]=swapped.loc[mask]
            cache[sig]={}
            for side in ['left','right']:
                peaks=br.detect_contacts(q,side)[0];period=np.diff(peaks)/33
                cache[sig][side]=peaks[:-1][(.45<=period)&(period<=1.2)]
        for side,ix in cache[sig].items():
            pred.extend((sub,run,side,t,i,pose.source_time_s.iat[i]) for i in ix)
p=pd.DataFrame(pred,columns='subject run side threshold window_index_0based time'.split())
p.to_csv(out/'vote_gap_prescore.csv.gz',index=False)
# Join scoring artifacts only after all video-only candidates have been frozen.
ref=pd.read_csv(out/'multi_open_event_scores.csv')
assert len(ref)==647 and set(ref.subject)==set(subjects)
ex=pd.read_csv(out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_excluded_frames.csv')
key=['subject','run','window_index_0based']
p=p.merge(ex[key].drop_duplicates().assign(exc=True),on=key,how='left').query('exc.isna()')
grouper=['subject','run','side']
refgroups=ref.groupby(grouper).groups
hits=np.zeros((len(thresholds),len(ref)),bool)
for key,q in p.groupby(grouper+['threshold']):
    idx=refgroups[key[:3]].to_numpy()
    e=abs(q.time.to_numpy()[:,None]-ref.loc[idx,'video_clock_s'].to_numpy())
    ok=e<=1/33+1e-9
    i,j=linear_sum_assignment(np.where(ok,e,10000));hits[key[3],idx[j[ok[i,j]]]]=True
assert np.array_equal(hits[0],ref.multi_hit) and np.array_equal(hits[-1],ref.base_hit)
lost8=(ref.subject=='Subj08')&(ref.run==99)&ref.base_hit&~ref.recheck_hit
gain9=(ref.subject=='Subj09')&(ref.run==63)&~ref.base_hit&ref.recheck_hit
assert (lost8.sum(),gain9.sum())==(25,3)
records=[];per=[]
for t,h in enumerate(hits):
    b=ref.base_hit.to_numpy();gain=h&~b;loss=~h&b
    records.append([t,h.sum(),gain.sum(),loss.sum(),h[lost8].sum(),h[gain9].sum(),2*h.sum()/(len(ref)+(p.threshold==t).sum())])
    for sub in subjects:
        ix=(ref.subject==sub)
        per.append([sub,t,h[ix].sum(),gain[ix].sum(),loss[ix].sum()])
s=pd.DataFrame(records,columns='gap hit gain loss saved8 kept9 f1'.split())
s.to_csv(out/'vote_gap_summary.csv',index=False);print(s.round(3).to_string(index=False))
u=pd.DataFrame(per,columns='subject gap hit gain loss'.split());u.to_csv(out/'vote_gap_subject.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for ax,ys,labels,title in zip(axes.flat,[['hit'],['gain','loss'],['saved8'],['kept9']],[['표 차이 적용'],['새로 맞힘','새로 놓침'],['기존 적중 회복'],['종전 복구 유지']],['개발군 ±1프레임 적중 / 647','기존 방식과 같은 접지 대조','08번 run99 · 손실 25건','09번 run63 · 복구 3건']):
    for y,l,c in zip(ys,labels,['#09796d','#b35432']):ax.step(s.gap,s[y],where='mid',c=c,label=l)
    ax.set(xlabel='최소 표 차이 (표)',ylabel='접지 수',title=title);ax.grid(alpha=.18)
    if ys==['hit']:ax.axhline(b.sum(),ls='--',c='grey',label='기존 241건')
    if ys==['kept9']:ax.set_ylim(-.15,3.2);ax.set_yticks(range(4))
    if ys==['saved8']:ax.set_ylim(0,26)
    ax.legend()
fig.savefig(out/'vote_gap_curve.png',dpi=155)
