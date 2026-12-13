from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from scipy.io import loadmat
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
pose=pd.read_csv(root/'experiments/landing_gate_hybrid_v1/artifacts/raw_pose/Subj11_run63_side_10s_to_22s_mediapipe.csv')
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj11/run_63_side_anonymized.avi'))
wh=np.array([cap.get(3),cap.get(4)])
joints=['hip','knee','ankle','heel','foot_index']
def points(side):
    cols=[f'{side}_{j}_{a}' for j in joints for a in 'xy']
    return pose[cols].to_numpy().reshape(-1,5,2)*wh
pts=np.stack([points('left'),points('right')],axis=1)
feet=pts[:,:,2:]
assert np.isfinite(feet).all()
# Bridge close approaches across the blurred frames, using endpoint motion.
from scipy.signal import find_peaks
center=feet[:,:,1:].mean(axis=2)
distance=np.linalg.norm(center[:,0]-center[:,1],axis=1)
crossings=find_peaks(-distance,distance=6)[0]
path=np.zeros(len(pose),int)
for c in crossings:
    if c<5 or c+5>=len(pose):continue
    l,r=c-2,c+2
    va=(feet[l]-feet[l-2])/2
    vb=(feet[r+2]-feet[r])/2
    def bridge(reverse):
        b=feet[r,::-1] if reverse else feet[r]
        v=vb[::-1] if reverse else vb
        return np.linalg.norm((b-feet[l])-(r-l)*va,axis=-1).sum()+np.linalg.norm((b-feet[l])-(r-l)*v,axis=-1).sum()
    if bridge(True)<bridge(False):
        # Place the assignment change where the two image tracks approach most closely.
        path[c+1:]^=1
frames=pose.source_frame_index.to_numpy()+1
swap=path!=path[np.flatnonzero(frames==387).item()]
fixed=pose.copy()
for j in joints[1:]:
    for axis in ['x','y','z','visibility']:
        cols=[f'{s}_{j}_{axis}' for s in ('left','right')]
        fixed.loc[swap,cols]=pose.loc[swap,cols[::-1]].to_numpy()
cap.release()
pred=[]
for side in ['left','right']:
    for label,source in [('old',pose),('new',fixed)]:
        for i in br.detect_contacts(source,side)[0]:
            pred.append((side,label,frames[i],pose.source_time_s[i]))
pred=pd.DataFrame(pred,columns=['side','model','frame','video_s'])
pred.to_csv(out/'s11_bilateral_candidates.csv',index=False)
# Verify only after saving poses' assignments and both complete peak sets.
mat=loadmat(root/'data/twente_sensor/Subj11/locked_test_extracted/Subj11/Subj11_run_63.mat',simplify_cells=True,variable_names=['Datastr'])['Datastr']
offset=-.0015
t=pose.source_time_s.to_numpy()
rows=[]
oldref=pd.read_csv(out/'s11r63_force_check.csv').query("side=='left' and frame in [392,417,567]")
for side in ['left','right']:
    allgt=np.array([e['initial_contact_s']-offset for e in br.force_strides(mat['Force'][side.capitalize()+'ForceData'],mat['Force']['FrameRate'],mat['Info']['subjMass'])])
    ids=np.flatnonzero((allgt>=t[0])&(allgt<=t[-1]))
    per={}
    for model in ['old','new']:
        p=pred.query('side==@side and model==@model')
        per[model]={}
        for r in p.itertuples():
            k=abs(allgt-r.video_s).argmin()
            if k in ids:
                e=(r.video_s-allgt[k])*1000
                if abs(e)<=140 and (k not in per[model] or abs(e)<abs(per[model][k][1])):per[model][k]=(r.frame,e)
    for k in ids:
        group='나머지 왼발' if side=='left' else '오른발 전체'
        if side=='left' and min(abs(allgt[k]-oldref.force_ic_video_s))<1e-6:group='기존 왼발 3건'
        rec=dict(side=side,group=group,gt=allgt[k])
        for model in ['old','new']:
            fr,e=per[model].get(k,(np.nan,np.nan))
            rec.update({model+'_frame':fr,model+'_ms':e,model+'_hit':abs(e)<=1000/33+1e-9})
        rows.append(rec)
s=pd.DataFrame(rows)
s.to_csv(out/'s11_bilateral_events.csv',index=False)
order=['기존 왼발 3건','나머지 왼발','오른발 전체']
summary=[]
for group in order+['전체']:
    g=s if group=='전체' else s[s.group==group]
    both=g.dropna(subset=['old_ms','new_ms'])
    summary.append([group,len(g),len(both),both.old_ms.abs().mean(),both.new_ms.abs().mean(),g.old_hit.sum(),g.new_hit.sum(),(~g.old_hit&g.new_hit).sum(),(g.old_hit&~g.new_hit).sum(),g.old_ms.isna().sum(),g.new_ms.isna().sum()])
b=pd.DataFrame(summary,columns='group n paired old_mae new_mae old_hit new_hit gain loss old_missing new_missing'.split())
print(b.to_string(index=False));print(s[s.group==order[0]].to_string(index=False));print(pred.groupby(['side','model']).size());print('swap',swap.sum(),len(t),t[[0,-1]])
# Inspect fixed-clock bilateral marker agreement with the video track, globally.
m=mat['Marker'];c=dict(zip(m['DataLabel'],m['MarkerData']));mt=np.arange(m['MarkerData'].shape[-1])/m['FrameRate']
def norm(a):return (a-np.nanmedian(a))/(np.nanpercentile(a,95)-np.nanpercentile(a,5))
for joint,key in [('heel','heel'),('toe','foot_index')]:
    mid=(pose.left_hip_x+pose.right_hip_x)/2
    v=norm(np.array([-(pose[side+'_'+key+'_x']-mid) for side in ['left','right']]))
    mval=[]
    for side in 'LR':
        foot=c[side+'CAL'][0] if joint=='heel' else (c[side+'1MT'][0]+c[side+'5MT'][0])/2
        mval.append(np.interp(t+offset,mt,foot-c['SACR'][0]))
    ref=norm(np.array(mval))
    print(joint,'L/R marker MAEs',np.nanmean(abs(v-ref),axis=1),np.nanmean(abs(np.where(swap,v[::-1],v)-ref),axis=1))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,ax=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
for a,cols,names,title in zip(ax,[['old_mae','new_mae'],['gain','loss']],[['보정 전','보정 후'],['새로 적중','새로 놓침']],['공통 대응 보폭 평균 절대오차 (ms)','±1프레임 적중 변화 (건)']):
    for i,col in enumerate(cols):
        rect=a.bar(np.arange(3)+(i-.5)*.36,b[col][:3],.36,label=names[i],color=['#386d80','#cf7038'][i]);a.bar_label(rect,fmt='%.1f' if a==ax[0] else '%.0f')
    a.set_xticks(np.arange(3),order);a.set_title(title);a.legend();a.margins(y=.15)
fig.savefig(out/'s11_bilateral_compare.png',dpi=160)
