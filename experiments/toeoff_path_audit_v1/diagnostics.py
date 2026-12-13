from pathlib import Path
import sys,cv2
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import spearmanr,theilslopes
O=Path(__file__).resolve().parent;E=O.parent
sys.path.insert(0,str(E/'boundary_regression_v1/src'))
import train_boundary_regression as br
join=pd.read_csv(E/'phase_boundary_audit_v2/coverage_join.csv')
miss=join[join._merge=='left_only'].copy();assert len(miss)==180 and set(miss.split)=={'development_oof'}
def posefile(sub,run):return E/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv'
for (sub,run,side),g in miss.groupby(['subject','run','side']):
 p=pd.read_csv(posefile(sub,run));t=p.source_time_s.to_numpy();fps=p.fps.iloc[0]
 final,signal,_=br.detect_contacts(p,side)
 raw=find_peaks(signal)[0];prom=find_peaks(signal,prominence=.35)[0]
 # SciPy enforces distance before prominence; compare actual gates in order.
 separated=find_peaks(signal,distance=round(.55*fps))[0]
 for i,r in g.iterrows():
    ref=r.force_initial_contact_s-r.sync_offset_s
    near=lambda ix:ix[abs(t[ix]-ref)<=.14+1e-9]
    candidates=near(final)
    eligible=[a for a,b in zip(final[:-1],final[1:]) if a in candidates and .45<=(b-a)/fps<=1.20]
    assert bool(eligible)==bool(r.same_side_candidate_found)
    if eligible:gate='link'
    elif len(candidates):
        gate='window_last_peak' if len(candidates)==1 and candidates[0]==final[-1] else 'duration'
    elif not len(near(raw)):
        gate='window_edge' if min(ref-t[0],t[-1]-ref)<.14 else 'no_local_peak'
    elif not len(near(separated)):gate='spacing'
    else:gate='prominence'
    cause='pose_low' if r.flag_pose_miss else 'opposite_only' if r.flag_foot_swap else gate
    miss.loc[i,['primary','signal_gate']]=[cause,gate]
miss.to_csv(O/'misses.csv',index=False)
trialindex=pd.MultiIndex.from_product([sorted(join.subject.unique()),[63,81,99]],names=['subject','run'])
groups=pd.crosstab([miss.subject,miss.run],miss.primary).reindex(trialindex,fill_value=0)
groups['total']=groups.sum(1);groups.to_csv(O/'misses_by_trial.csv');groups.groupby(level=0).sum().to_csv(O/'misses_by_subject.csv')
print(groups.groupby(level=0).sum().to_string());print('primary',miss.primary.value_counts().to_dict(),'gate',miss.signal_gate.value_counts().to_dict(),'low_sync',miss.flag_sync_low.sum())
df=pd.read_csv(E/'boundary_regression_v1/artifacts/development_matched_strides.csv')
er=pd.read_csv(E/'phase_boundary_audit_v1/signed_errors_ms.csv');assert np.array_equal(df.subject,er.subject)
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
tiles=[];outrows=[]
for ax,(sub,run,event,field) in zip(axes,[('Subj07',63,'TO','target_recovery_offset_s'),('Subj12',99,'IC','target_ic_offset_s')]):
 g=df[(df.subject==sub)&(df.run==run)].copy()
 g['err']=er.loc[g.index,event]
 g['time']=g.detected_start_source_time_s+g[field];g=g.sort_values('time')
 cap=cv2.VideoCapture(str(E.parent/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_{run}_side_anonymized.avi'))
 assert cap.isOpened()
 p=pd.read_csv(posefile(sub,run));times=p.source_time_s.to_numpy()
 tail=g[g.err.abs()>50]
 for title,q in [('all',g),('tail',tail)]:
    slope=theilslopes(q.err.to_numpy(copy=True),q.time.to_numpy(copy=True)).slope
    print(sub,run,title,len(q),(q.err>0).sum(),(q.err<0).sum(),'median',np.median(q.err),'slope',slope,'rho',spearmanr(q.time,q.err).statistic)
    for side,z in q.groupby('side'):
        if len(z)>2:print(' foot',side,len(z),round(z.err.median(),2),round(theilslopes(z.err.to_numpy(copy=True),z.time.to_numpy(copy=True)).slope,2))
 for side,z in g.groupby('side'):ax.scatter(z.time,z.err,label=side)
 ax.axhspan(-50,50,color='gray',alpha=.12);ax.axhline(0,color='gray');ax.set(xlabel='Time in source video (s)',ylabel='Signed error (ms)',title=f'{sub} run{run} {event}');ax.legend()
 for _,r in tail.iloc[[0,len(tail)//2,-1]].iterrows():
    for kind,sec in [('reference',r.time),('prediction',r.time+r.err/1000)]:
        j=int(np.argmin(abs(times-sec)));fr=int(p.source_frame_index.iloc[j]);cap.set(cv2.CAP_PROP_POS_FRAMES,fr)
        ok,im=cap.read();assert ok
        h,w=im.shape[:2]
        # Extraction stores MediaPipe image-normalized XY.
        for side,col in [(r.side,(30,230,240))]:
            pts=[]
            for joint in ['hip','knee','ankle','heel','foot_index']:
                pts.append([p[f'{side}_{joint}_{dim}'].iloc[j] for dim in ['x','y']])
            if np.isfinite(pts).all():cv2.polylines(im,[np.rint(np.array(pts)*[w,h]).astype('int32')],False,col,3)
        im=cv2.resize(im,(360,240));cv2.rectangle(im,(0,0),(360,24),(20,20,20),-1)
        cv2.putText(im,f'{sub} {run} {r.side} {kind} F{fr}',(4,18),0,.51,(255,255,255),1,cv2.LINE_AA);tiles.append(im)
        outrows.append([sub,run,r.side,kind,fr,r.time,r.err])
 cap.release()
fig.savefig(O/'tail_time.png',dpi=140)
cv2.imwrite(str(O/'tail_frames.jpg'),np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]))
pd.DataFrame(outrows,columns=['subject','run','side','source','frame0','reference_time','err_ms']).to_csv(O/'tail_frames.csv',index=False)
