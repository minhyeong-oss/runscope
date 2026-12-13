from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.io import loadmat
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
color=pd.read_csv(out/'recheck_color_prescore.csv')
subjects=color.subject.unique().tolist()
assert set(subjects)=={'Subj08','Subj09','Subj10'}
paths=pd.read_csv(out/'dev_bilateral_assignments.csv')
off=pd.read_csv(br.EXPERIMENT/'artifacts/development_matched_strides.csv',usecols=['subject','run','sync_offset_s','sync_correlation']).drop_duplicates().set_index(['subject','run'])
audit=root/'work/landing_blind_study_v2/private/twente_development_tolerance_v1'
gt=pd.read_csv(audit/'private_development_contacts.csv').query('subject in @subjects')
ex=pd.read_csv(audit/'private_excluded_frames.csv')
keys=['subject','run','window_index_0based']
pred=pd.read_csv(out/'dev_bilateral_recheck_prescore.csv').merge(ex[keys].drop_duplicates().assign(ignore=True),on=keys,how='left')
pred=pred[pred.ignore.isna()]
rows=[]
for (sub,run),c in color.groupby(['subject','run']):
    c=c.set_index('i')
    pose=pd.read_csv(br.POSE_ROOT/f'{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
    m=loadmat(br.mat_path(sub,run),simplify_cells=True,variable_names=['Datastr'])['Datastr']['Marker']
    data=dict(zip(m['DataLabel'],m['MarkerData']));mt=np.arange(m['MarkerData'].shape[-1])/m['FrameRate']
    t=pose.source_time_s.to_numpy()+off.loc[(sub,run),'sync_offset_s']
    clip=(mt>=t[0])&(mt<=t[-1])
    sg=np.sign(np.nanmedian(np.concatenate([(data[z+'1MT'][0]-data[z+'CAL'][0])[clip] for z in 'LR'])))
    vs=np.sign((pose.nose_x-(pose.left_hip_x+pose.right_hip_x)/2).median())
    votes=[]
    for j in ['heel','foot_index']:
        ff=[data[z+'CAL'][0] if j=='heel' else (data[z+'1MT'][0]+data[z+'5MT'][0])/2 for z in 'LR']
        product=vs*(pose['left_'+j+'_x']-pose['right_'+j+'_x'])*np.interp(t,mt,sg*(ff[0]-ff[1]))
        votes.append(np.sign(product))
    votes=np.array(votes)
    def identity(i):
        v=votes[:,i-1:i+2]
        return 0 if (v==1).all() else 1 if (v==-1).all() else -1
    saved=paths.query('subject==@sub and run==@run').reset_index(drop=True)
    for side,g in gt.query('subject==@sub and run==@run').groupby('side'):
        hits={}
        for model in ['base','recheck']:
            q=pred.query('subject==@sub and run==@run and side==@side and model==@model')
            err=abs(q.time.to_numpy()[:,None]-g.video_clock_s.to_numpy())
            ok=err<=1/33+1e-9
            i,j=linear_sum_assignment(np.where(ok,err,10000));hits[model]={int(b):q.window_index_0based.iloc[a] for a,b in zip(i,j) if ok[a,b]}
        lost=sub=='Subj08'
        win,other=('base','recheck') if lost else ('recheck','base')
        for target in sorted(hits[win].keys()-hits[other].keys()):
            i=int(hits[win][target]);anchor=c.index[0];prev=c.index[c.index<=i]
            last=int(prev[-1]) if len(prev) else -1
            anc=identity(anchor);curr=identity(i)
            sep=identity(last) if last>=0 else -1
            row=c.loc[last] if last>=0 else None
            decision=int(saved.recheck.iloc[last]) if last>=0 else -1
            rel=('불명' if min(anc,sep)<0 or last<0 else '기준 장면' if last==anchor else '일치' if (decision==(anc^sep)) else '불일치')
            rows.append(dict(subject=sub,run=run,side=side,case='손실' if lost else '복구',i=i,frame=int(saved.frame.iloc[i]),anchor=int(anchor),last=last,anchor_swap=anc,open_swap=sep,event_swap=curr,open_choice=decision,event_choice=int(saved.recheck.iloc[i]),color_relative=rel,sync_corr=off.loc[(sub,run),'sync_correlation'],**{k:row[k] if row is not None else np.nan for k in ['keep','swap','shoe_keep','shoe_swap','shin_keep','shin_swap']}))
a=pd.DataFrame(rows);assert list(a.groupby('subject').size())==[55,11,12]
a.to_csv(out/'recheck_color_78.csv',index=False)
for key in ['anchor_swap','color_relative']:
 print(pd.crosstab(a.subject,a[key]))
for sub,g in a.groupby('subject'):
 valid=g.event_swap>=0
 print(sub,'event raw / corrected / known',sum(g.event_swap==0),sum((g.event_swap==g.event_choice)&valid),sum(valid))
print(a.groupby(['subject','run']).agg(n=('i','size'),anchor=('anchor_swap','first'),sync=('sync_corr','first'),opens=('last','nunique')).round(3))
print('abs open decisions correct/incorrect/unknown')
print(pd.crosstab(a.subject,np.where((a.open_swap<0)|(a['last']<0),'unknown',np.where(a.open_swap==a.open_choice,'correct','incorrect'))))
