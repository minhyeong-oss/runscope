"""Exploratory descriptors only, using frozen Twente development predictions."""
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
exp=out.parent
sys.path.insert(0,str(exp/'boundary_regression_v1/src'))
import train_boundary_regression as br
raw=pd.read_csv(exp/'boundary_regression_v1/artifacts/development_matched_strides.csv')
errors=pd.read_csv(exp/'phase_boundary_audit_v1/signed_errors_ms.csv')
miss=pd.read_csv(exp/'toeoff_path_audit_v1/misses.csv')
assert set(raw.subject)=={'Subj05','Subj06','Subj07','Subj08','Subj09','Subj10','Subj12'}
assert (raw.subject==errors.subject).all() and len(errors)==460
raw['bias']=errors.TO
features=[];cases=[];illustrations=[];components=[]
eligible=pd.read_csv(exp/'phase_boundary_audit_v2/coverage_join.csv')
eligible=eligible[eligible.split=='development_oof']
for sub,run in sorted(set(zip(raw.subject,raw.run))|set(zip(miss.subject,miss.run))):
    rows=raw[(raw.subject==sub)&(raw.run==run)]
    pose=pd.read_csv(exp/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
    vid=exp.parent/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_{run}_side_anonymized.avi'
    cap=cv2.VideoCapture(str(vid))
    assert cap.isOpened()
    wh=np.array([cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT)])
    t=pose.source_time_s.to_numpy();fps=pose.fps.iloc[0]
    for side in ('left','right'):
        g=rows[rows.side==side]
        opp='left' if side=='right' else 'right'
        peaks,signal,direction=br.detect_contacts(pose,side)
        op,osig,_=br.detect_contacts(pose,opp)
        def xy(j):
            return np.column_stack([br.interpolate_column(pose,side+'_'+j+'_'+a) for a in 'xy'])*wh
        knee,ank,heel,toe,hip=map(xy,['knee','ankle','heel','foot_index','hip'])
        length=np.median(np.linalg.norm(knee-ank,axis=1))
        def angle(vec):return np.degrees(np.arctan2(-vec[:,1],direction*vec[:,0]))
        foot=angle(toe-heel)
        u=knee-ank;v=toe-ank
        joint=np.degrees(np.arccos(np.clip((u*v).sum(axis=1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)),-1,1)))
        rise=-np.gradient(toe[:,1]-hip[:,1],t)/length
        for _,r in g.iterrows():
            # Features anchored to video candidates only; no force or TO prediction selects the windows.
            i=np.argmin(abs(t-r.detected_start_source_time_s));phase=(t-t[i])/r.detected_stride_duration_s
            band=lambda x,a,b: np.median(x[(phase>=a)&(phase<=b)])
            features.append([sub,run,side,r.bias,foot[i],120/r.detected_stride_duration_s,band(joint,.10,.25),band(rise,.30,.48)])
        rawpk=find_peaks(signal)[0];sep=find_peaks(signal,distance=round(.55*fps))[0]
        filt=miss[(miss.subject==sub)&(miss.run==run)&(miss.side==side)&(miss.primary=='spacing')]
        for _,r in filt.iterrows():
            ref=r.force_initial_contact_s-r.sync_offset_s
            a=rawpk[np.argmin(abs(t[rawpk]-ref))]
            neighbors=sep[(abs(sep-a)<round(.55*fps))&(signal[sep]>=signal[a])]
            if not len(neighbors):
                cases.append([sub,run,side,ref,t[a],np.nan,np.nan,np.nan,r.flag_sync_low]);continue
            b=neighbors[np.argmin(abs(neighbors-a))]
            od=min(abs(t[op]-t[b]),default=np.inf)*1000
            gap=np.linalg.norm((heel[b]-np.array([pose.loc[b,opp+'_heel_'+dim] for dim in 'xy'])*wh))/length
            # Reconstruct the exact smoothed score as the sum of three components.
            mid=(br.interpolate_column(pose,'left_hip_x')+br.interpolate_column(pose,'right_hip_x'))/2
            terms=[direction*(br.interpolate_column(pose,side+'_heel_x')-mid),
                   br.interpolate_column(pose,side+'_heel_y')-br.interpolate_column(pose,side+'_hip_y'),
                   br.interpolate_column(pose,side+'_foot_index_y')-br.interpolate_column(pose,side+'_hip_y')]
            parts=np.stack([w*savgol_filter(br.robust_z(vec),9,2) for w,vec in zip([.62,.25,.13],terms)])
            assert np.allclose(parts.sum(axis=0),signal)
            gain=parts[:,b]-parts[:,a]
            contacts=eligible[(eligible.subject==sub)&(eligible.run==run)&(eligible.side==side)]
            dist=min(abs(contacts.force_initial_contact_s-contacts.sync_offset_s-t[b]))*1000
            components.append([sub,run,side,ref,*gain,dist])
            cases.append([sub,run,side,ref,t[a],t[b],od,gap,r.flag_sync_low])
            if not {ix[0] for ix in illustrations}&{sub} and len(illustrations)<3:
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(pose.source_frame_index.iloc[b]));ok,im=cap.read()
                if ok:
                    for ss,color in [(side,(255,180,0)),(opp,(0,180,255))]:
                        points=np.array([[pose.loc[b,ss+'_'+j+'_'+a] for a in 'xy'] for j in ('hip','knee','ankle','heel','foot_index')])*wh
                        if np.isfinite(points).all():cv2.polylines(im,[np.int32(points)],False,color,4)
                    w=abs(t-ref)<.65
                    illustrations.append((sub,run,side,ref,t[a],t[b],od,t[w]-ref,signal[w],osig[w],im[:,:,::-1]))
    cap.release()
cols=['subject','run','side','bias','foot_pitch_deg','cadence_spm','ankle_angle_deg','toe_rise_shanks_s']
df=pd.DataFrame(features,columns=cols);assert len(df)==460
by=df.groupby('subject')[cols[3:]].mean()
corr=[]
for col in cols[4:]:
    vals=[spearmanr(g.bias,g[col]).statistic for k in by.index for g in [by.drop(k)]]
    corr.append([col,spearmanr(by.bias,by[col]).statistic,min(vals),max(vals)])
print(by.round(2));print(pd.DataFrame(corr).round(2))
by.to_csv(out/'runner_features.csv')
z=pd.DataFrame(cases,columns=['subject','run','side','ref','local','stronger','opposite_peak_ms','heel_gap_shanks','low_sync'])
print('spacing',len(z),'identified',z.stronger.count(),'opposite within 1 frame',sum(z.opposite_peak_ms<=30.31),'close heels',sum(z.heel_gap_shanks<=.25))
terms=pd.DataFrame(components,columns=['subject','run','side','ref','heel_forward','heel_vertical','toe_vertical','nearest_same_force_ms'])
print('dominant differences',terms[['heel_forward','heel_vertical','toe_vertical']].idxmax(axis=1).value_counts().to_dict(),'same force within140',sum(terms.nearest_same_force_ms<=140))
terms.to_csv(out/'spacing_components.csv',index=False)
assert len(z)==93
z.to_csv(out/'spacing_trace.csv',index=False)
fig,axes=plt.subplots(len(illustrations),2,figsize=(11,3*len(illustrations)),layout='constrained')
for (sub,run,side,ref,a,b,od,t,y,oy,im),(ax,img) in zip(illustrations,axes):
    ax.plot(t,y,label='target foot');ax.plot(t,oy,label='other foot',alpha=.65);ax.axvline(0,color='gray',label='force IC');ax.axvline(a-ref,ls=':',color='black',label='suppressed');ax.axvline(b-ref,ls='--',color='purple',label='stronger')
    ax.set(title=f'{sub} run{run} {side} | competing peak {1000*(b-ref):+.0f} ms',xlabel='seconds relative to aligned force IC',ylabel='candidate score')
    img.imshow(im);img.set_axis_off();img.set_title('Stronger peak: target cyan, opposite orange')
axes[0,0].legend(fontsize=7,ncol=2);fig.savefig(out/'spacing_examples.png',dpi=135)
