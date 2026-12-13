from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
mat=loadmat(root/'data/twente_sensor/Subj11/locked_test_extracted/Subj11/Subj11_run_63.mat',variable_names=['Datastr'],simplify_cells=True)['Datastr']
m=mat['Marker'];f=mat['Force']; coords=dict(zip(m['DataLabel'],m['MarkerData']))
mt=np.arange(m['MarkerData'].shape[-1])/m['FrameRate']
clip=(mt>=10)&(mt<22)
direction=np.sign(np.nanmedian(np.concatenate([(coords[s+j][0]-coords[s+'CAL'][0])[clip] for s in 'LR' for j in ('1MT','5MT')])))
assert abs(direction)==1
marker=direction*(coords['LCAL'][0]-coords['SACR'][0])
pose=pd.read_csv(root/'experiments/landing_gate_hybrid_v1/artifacts/raw_pose/Subj11_run63_side_10s_to_22s_mediapipe.csv')
offset,corr=br.synchronization_offset(m,pose)
vt=pose.source_time_s.to_numpy()+offset
peaks,_,vd=br.detect_contacts(pose,'left')
get=lambda col:br.interpolate_column(pose,col)
video=vd*(get('left_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2)
smooth=savgol_filter(video,9,2)
ft=np.array([e['initial_contact_s'] for e in br.force_strides(f['LeftForceData'],f['FrameRate'],mat['Info']['subjMass'])])
ref=pd.read_csv(out/'s11r63_force_check.csv').query("side=='left' and frame in [392,417,567]")
def peak(t,s,c,w):
    ix=np.flatnonzero((abs(t-c)<=w+1e-10)&np.isfinite(s))
    k=ix[np.argmax(s[ix])]
    return k,k in (ix[0],ix[-1])
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(1,3,figsize=(14,4.4),sharey=True,layout='constrained')
rows=[]
for ax,r in zip(axs,ref.itertuples()):
    i=int(r.candidate_frame);assert i in peaks and pose.source_frame_index[i]+1==r.frame
    gt=ft[np.argmin(abs(ft-(r.force_ic_video_s+offset)))];assert abs(gt-r.force_ic_video_s-offset)<1e-8
    k,edge=peak(mt,marker,gt,.25); assert not edge
    v,ve=peak(vt,video,vt[i],.12);sm,se=peak(vt,smooth,vt[i],.12);assert not (ve or se)
    assert np.isfinite(marker[abs(mt-gt)<=.25]).all()
    for w in [.20,.30]:
        assert peak(mt,marker,gt,w)[0]==k
    vals=[mt[k],vt[v],vt[sm],vt[i]]
    rows.append([int(r.frame),gt,*vals,*((np.array(vals)-gt)*1000)])
    for tt,sig,k0,col,name in [(mt,marker,k,'#007c6f','마커'),(vt,video,v,'#a44c18','영상 포즈')]:
        ids=abs(tt-gt)<=.25
        y=(sig[ids]-sig[ids].min())/np.ptp(sig[ids])
        ax.plot((tt[ids]-gt)*1000,y,color=col,marker='.' if name=='영상 포즈' else None,label=name)
        ax.scatter((tt[k0]-gt)*1000,(sig[k0]-sig[ids].min())/np.ptp(sig[ids]),color=col,zorder=5)
    ax.axvline((vt[i]-gt)*1000,ls='--',color='#69578c',label='기존 후보')
    ax.axvline(0,color='black',lw=1,label='왼발 힘판 접지');ax.set_title(f'F{int(r.frame)}');ax.set_xlabel('힘판 접지 기준 센서 시간 (ms)')
axs[0].set_ylabel('뒤꿈치 전방 위치 (구간별 0~1)');fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',ncol=4)
fig.savefig(out/'s11r63_marker_peak.png',dpi=160)
s=pd.DataFrame(rows,columns=['frame','force_s','marker_s','video_s','smoothed_video_s','candidate_s','marker_ms','video_ms','smoothed_video_ms','candidate_ms']);s.to_csv(out/'s11r63_marker_peak.csv',index=False)
print(s.round(5).to_string(index=False));print(m['FrameRate'],f['FrameRate'],direction,vd,offset,corr)
