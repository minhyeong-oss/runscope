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
from scipy.signal import find_peaks
dest=out/'s10_four_frame_off';dest.mkdir(exist_ok=True)
change=(f>=350)&(f<=353)
assert mask[change].all() and change.sum()==4
off=q.copy();off.loc[change]=p.loc[change]
dest=out/'s10_y_motion';dest.mkdir(exist_ok=True)
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
wh=np.array([cap.get(3),cap.get(4)])
frames=np.arange(349,356);ix=np.searchsorted(f,frames)
cols=['heel','foot_index','hip']
xy=np.stack([off.iloc[ix][[f'right_{joint}_x',f'right_{joint}_y']].to_numpy()*wh for joint in cols],axis=1)
print(wh,xy.round(1))
ys=pd.DataFrame(xy[:,:,1],index=frames,columns=cols)
for j,w in [('heel',.25),('foot_index',.13)]:
    ref=br.interpolate_column(q,'right_'+j+'_y')-br.interpolate_column(q,'right_hip_y')
    scale=w/(np.ptp(np.percentile(ref,[25,75]))*wh[1])
    ys[j+'_relative']=ys[j]-ys.hip
    ys[j+'_score']=(ys[j+'_relative']-np.median(ref)*wh[1])*scale
    print(j,'score breakdown foot,hip',np.stack([ys[j].diff(),-ys.hip.diff()],axis=1)[[3,4]]*scale)
print(ys.diff().loc[[352,353]].to_string())
ys.to_csv(dest/'heights.csv')
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,cs,title in zip(axes,[cols,['heel_relative','foot_index_relative']],[ '각 점의 영상 수직 이동','오른쪽 엉덩이 기준 수직 이동']):
    for col,name in zip(cs,['뒤꿈치','발끝','오른쪽 엉덩이']):
        ax.plot(frames,ys[col]-ys.at[351,col],'.-',label=name)
    ax.axvspan(351,353,color='grey',alpha=.1);ax.invert_yaxis();ax.legend();ax.set(title=title,xlabel='영상 프레임',ylabel='F351 대비 위치 변화 (px, 아래로 갈수록 하강)')
fig.savefig(dest/'heights.png',dpi=160)
lo=np.maximum(0,xy.min(axis=(0,1))-80).astype(int);hi=np.minimum(wh,xy.max(axis=(0,1))+80).astype(int)
cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]-1));seq=[]
for i,n in enumerate(frames):
    ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==n
    rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    canvas=Image.new('RGB',(700,435),'#182632');d=ImageDraw.Draw(canvas)
    d.text((5,4),f'F{n}    original / evaluated points    heel=cyan  toe=orange  hip=pink',fill='white')
    for k in range(2):
        view=rgb.copy()
        if k:
            for pt,color in zip(xy[i],[(0,245,245),(255,151,40),(255,90,178)]):cv2.circle(view,tuple(pt.round().astype(int)),7,color,2,cv2.LINE_AA)
        im=Image.fromarray(view[lo[1]:hi[1],lo[0]:hi[0]]);im.thumbnail((348,407));canvas.paste(im,(350*k,23))
    seq.append(canvas)
cap.release();seq[0].save(dest/'motion.gif',save_all=True,append_images=seq[1:],duration=440,loop=0)
sheet=Image.new('RGB',(700,3*435))
for k in range(3):sheet.paste(seq[2+k],(0,k*435))
sheet.save(dest/'inspection.jpg')
# Local appearance check around the estimated hip, independent of force.
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
cap.set(cv2.CAP_PROP_POS_FRAMES,350);gray=[]
for i in range(3):
    ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==351+i
    gray.append(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
cap.release()
for i in range(2):
    mask0=np.zeros_like(gray[i]);cv2.circle(mask0,tuple(xy[i+2,2].round().astype(int)),35,255,-1)
    pts=cv2.goodFeaturesToTrack(gray[i],50,.01,3,mask=mask0)
    fwd,good,_=cv2.calcOpticalFlowPyrLK(gray[i],gray[i+1],pts,None);back,good2,_=cv2.calcOpticalFlowPyrLK(gray[i+1],gray[i],fwd,None)
    keep=(good.ravel()>0)&(good2.ravel()>0)&(np.linalg.norm((back-pts)[:,0],axis=1)<=1)
    dy=(fwd-pts)[keep,0,1];print('texture',351+i,len(dy),np.percentile(dy,[10,50,90]))
gt=pd.read_csv(out/'multi_open_event_scores.csv').query('subject=="Subj10" and run==99 and side=="right"').video_clock_s.to_numpy()
t=p.source_time_s.to_numpy()[np.searchsorted(f,[351,352,353])];ref=gt[np.argmin(abs(gt-t[0]))];print('force',((t-ref)*1000).round(1))
