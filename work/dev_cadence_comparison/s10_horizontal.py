from pathlib import Path
import sys
import numpy as np,pandas as pd,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.signal import savgol_filter
from PIL import Image,ImageDraw
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
sub='Subj10';run=99
p=pd.read_csv(br.POSE_ROOT/'Subj10_run99_side_10s_to_22s_mediapipe.csv')
f=p.source_frame_index.to_numpy()+1
cont=pd.read_csv(out/'dev_bilateral_assignments.csv').query("subject=='Subj10' and run==99").continuous.to_numpy(bool)
v=pd.read_csv(out/'multi_open_votes.csv').query("subject=='Subj10' and run==99")
at=np.searchsorted(v.frame,f,'right')-1;k=at.clip(min=0)
gap=(v.swap-v.keep).to_numpy()[k]
mask=(at>=0)&(abs(gap)>=19)&((gap>0)^cont[np.searchsorted(f,v.frame)][k]^cont)
q=p.copy()
for j in ['knee','ankle','heel','foot_index']:
 for a in ['x','y','z','visibility']:
    cols=[f'{s}_{j}_{a}' for s in ['left','right']]
    q.loc[mask,cols]=p.loc[mask,cols[::-1]].to_numpy()
dest=out/'s10_horizontal';dest.mkdir(exist_ok=True)
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'));width=cap.get(3);cap.release()
direction=br.detect_contacts(p,'right')[2]
print('direction,width',direction,width)
def coord(df,key):return direction*width*br.interpolate_column(df,key)
hip=(coord(p,'left_hip_x')+coord(p,'right_hip_x'))/2
base,correct=[coord(df,'right_heel_x') for df in (p,q)]
assert np.allclose(hip,(coord(q,'left_hip_x')+coord(q,'right_hip_x'))/2)
idx=np.searchsorted(f,349);win=(f>=343)&(f<=359)
df=pd.DataFrame(dict(frame=f,swap=mask,hip=hip,base=base,correct=correct))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(3,2,figsize=(11,7),sharex=True,sharey='row',layout='constrained')
for col,(heel,name,label) in enumerate([(base,'base','기존'),(correct,'correct','19표 보정')]):
    rel=heel-hip;raw=.62*br.robust_z(rel);sm=savgol_filter(raw,9,2)
    for key,val in [('rel',rel),('raw',raw),('sm',sm)]:df[name+'_'+key]=val
    for ax,items in zip(axs[:,col],[[(heel-heel[idx],'뒤꿈치'),(hip-hip[idx],'골반 중점')],[(rel,'뒤꿈치 − 골반 중점')],[(raw,'평활 전'),(sm,'9프레임 평활 후')]]):
        for series,l in items:ax.plot(f[win],series[win],'.-',label=l)
        for n in f[mask&win]:ax.axvspan(n-.5,n+.5,alpha=.08,color='#8840aa')
        ax.legend(fontsize=8);ax.set_xticks([343,346,349,350,351,353,356,359])
    axs[0,col].set_title(label)
for ax,l in zip(axs[:,0],['F349 대비 전방 이동 (px)','골반 기준 전방 위치 (px)','가중 전방 점수']):ax.set_ylabel(l)
fig.supxlabel('영상 프레임 · 음영은 좌우 교환 · 양수는 진행 방향')
fig.savefig(dest/'raw_smooth.png',dpi=155)
df.to_csv(dest/'video_signals.csv',index=False)
z=df.query('348<=frame<=355').copy()
print(z.round(3).to_string(index=False))
# Per-frame swap effects on smoothed F349→350 change with before/after normalizations separated.
effect=.62*(correct-base)/max(np.ptp(np.percentile(correct-hip,[25,75])),1e-6)
n=idx+1
imp=[]
for j in range(n-5,n+5):
    pulse=np.zeros(len(f));pulse[j]=effect[j];ss=savgol_filter(pulse,9,2)
    if abs(ss[n]-ss[n-1])>1e-8:imp.append((f[j],round(ss[n]-ss[n-1],4)))
print('swap contributions to difference in slope',imp)
gif=Image.open(out/'s10_right_gate/tracking.gif');frames=[]
for fr in range(345,358):
    gif.seek(fr-338);frames.append(gif.convert('RGB'))
frames[0].save(dest/'motion.gif',save_all=True,append_images=frames[1:],duration=350,loop=0)
frames[4].save(dest/'349.jpg');frames[5].save(dest/'350.jpg')
gt=pd.read_csv(out/'multi_open_event_scores.csv').query('subject=="Subj10" and run==99 and side=="right"').video_clock_s.to_numpy()
tt=p.source_time_s.to_numpy();ref=gt[np.argmin(abs(gt-tt[n]))]
print('errors',((tt[idx:idx+5]-ref)*1000).round(1))
