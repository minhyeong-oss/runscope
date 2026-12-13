from pathlib import Path
import sys
import numpy as np,pandas as pd,cv2
from PIL import Image,ImageDraw
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
p=pd.read_csv(root/'experiments/landing_gate_hybrid_v1/artifacts/raw_pose/Subj11_run63_side_10s_to_22s_mediapipe.csv')
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj11/run_63_side_anonymized.avi'))
wh=np.array([cap.get(3),cap.get(4)])
g=lambda k:br.interpolate_column(p,k)
peaks,total,d=br.detect_contacts(p,'left')
features=np.array([.62*br.robust_z(d*(g('left_heel_x')-(g('left_hip_x')+g('right_hip_x'))/2)),.25*br.robust_z(g('left_heel_y')-g('left_hip_y')),.13*br.robust_z(g('left_foot_index_y')-g('left_hip_y'))])
terms=savgol_filter(features,9,2)
assert np.allclose(total,terms.sum(axis=0))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(1,3,figsize=(12,3.8),sharey=True,layout='constrained')
offs=np.arange(-3,7)
sheets=[Image.new('RGB',(1200,240),'#243040') for _ in offs]
for col,n in enumerate([392,417,567]):
    i=np.flatnonzero(p.source_frame_index.to_numpy()==n-1).item();assert i in peaks
    fs=i+offs
    for vals,name in zip([*terms,total],['뒤꿈치 전방','뒤꿈치 수직','발끝 수직','합계']):
        axs[col].plot(offs,vals[fs],'.-',label=name)
    print(n,'peaks rel',offs[np.argmax(terms[:,fs],axis=1)],'scores@0-1+4',np.round(terms[:,[i-1,i,i+4]],2))
    axs[col].axvline(0,ls=':',color='black');axs[col].set_title(f'왼발 F{n}');axs[col].set_xlabel('기존 후보 기준 프레임')
    pts=np.stack([p.loc[fs,[f'{s}_{j}_{a}' for j in ['hip','knee','ankle','heel','foot_index'] for a in 'xy']].to_numpy().reshape(-1,5,2)*wh for s in ['left','right']])
    lo=np.maximum(0,np.nanmin(pts,axis=(0,1,2))-25).astype(int);hi=np.minimum(wh,np.nanmax(pts,axis=(0,1,2))+25).astype(int)
    cap.set(cv2.CAP_PROP_POS_FRAMES,n-1+int(offs[0]))
    for z,off in enumerate(offs):
        ok,b=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==n+off
        raw=b.copy()
        for leg,color in [(1,(30,160,220)),(0,(250,245,20))]:
            xy=pts[leg,z].astype(int)
            for a,j in [(0,1),(1,2),(2,3),(3,4),(4,2)]:cv2.line(b,tuple(xy[a]),tuple(xy[j]),color,2,cv2.LINE_AA)
        im=Image.fromarray(cv2.cvtColor(np.hstack([a[lo[1]:hi[1],lo[0]:hi[0]] for a in [raw,b]]),cv2.COLOR_BGR2RGB));im.thumbnail((394,207))
        sheets[z].paste(im,(col*400,24));ImageDraw.Draw(sheets[z]).text((col*400+4,4),f'F{n+off}  |  candidate {off:+d}',fill='white')
axs[0].legend(fontsize=8);fig.savefig(out/'s11r63_candidate.png',dpi=160)
sheets[0].save(out/'s11r63_window.gif',save_all=True,append_images=sheets[1:],duration=350,loop=0)
preview=Image.new('RGB',(1200,720))
for j,z in enumerate([3,5,7]):preview.paste(sheets[z],(0,j*240))
preview.save(out/'s11r63_check.jpg')
# Final clock and scoring check using this trial only.
from scipy.io import loadmat
from scipy.signal import find_peaks
mat=loadmat(root/'data/twente_sensor/Subj11/locked_test_extracted/Subj11/Subj11_run_63.mat',simplify_cells=True,variable_names=['Datastr'])['Datastr']
m=mat['Marker']; labels=list(m['DataLabel'])
sync,corr=br.synchronization_offset(m,p)
print('sync',sync,corr)
mt=np.arange(m['MarkerData'].shape[2])/m['FrameRate']
def marker(name):return m['MarkerData'][labels.index(name),0]-m['MarkerData'][labels.index('SACR'),0]
ev=pd.read_csv(out/'frozen_reference_stride_details.csv').query("subject=='Subj11' and run==63").copy()
t=p.source_time_s.to_numpy()
for side in ['left','right']:
    force=br.force_strides(mat['Force'][side.capitalize()+'ForceData'],mat['Force']['FrameRate'],mat['Info']['subjMass'])
    ft=np.array([z['initial_contact_s'] for z in force])-sync
    pos=g(side+'_heel_x')-(g('left_hip_x')+g('right_hip_x'))/2
    for name in ['LCAL','RCAL']:
        sig=marker(name);ok=np.isfinite(sig)
        mapped=np.interp(t+sync,mt[ok],sig[ok])
        print(side,name,'signed corr',np.corrcoef(pos,mapped)[0,1])
    mask=ev.side==side
    for k,v in ev[mask].iterrows():
        assert np.min(abs(ft-v.force_ic_video_s))<1e-7
        i=v.candidate_frame
        ev.loc[k,'video_candidate_s']=t[i]
        ev.loc[k,'raw_error_ms']=1000*(t[i]-v.force_ic_video_s)
        ev.loc[k,'frame']=int(p.source_frame_index.iloc[i])+1
ev.to_csv(out/'s11r63_force_check.csv',index=False)
fig,ax=plt.subplots(figsize=(9,3.2),layout='constrained')
for side,name in [('left','왼발'),('right','오른발')]:
    v=ev[ev.side==side];ax.plot(v.video_candidate_s,v.raw_error_ms,'o-',label=name)
    for r in v.itertuples():
        if r.frame in [392,417,567] and side=='left':ax.annotate(f'F{int(r.frame)}',(r.video_candidate_s,r.raw_error_ms),xytext=(2,8),textcoords='offset points')
ax.axhline(0,color='gray',ls=':');ax.legend();ax.set(xlabel='영상 시각 (초)',ylabel='후보 − 힘판 (ms)',title='run63 · 같은 발 힘판과 매칭된 후보 22개')
fig.savefig(out/'s11r63_force_check.png',dpi=145)
