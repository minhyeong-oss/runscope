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
dest=out/'s10_hip_flow';dest.mkdir(exist_ok=True)
change=(f>=350)&(f<=353)
assert mask[change].all() and change.sum()==4
off=q.copy();off.loc[change]=p.loc[change]
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
w,h=cap.get(3),cap.get(4); cap.set(cv2.CAP_PROP_POS_FRAMES,348)
opt=off.right_hip_y.to_numpy().copy()*h
rows=[]
for frame in range(349,361):
    ok,image=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==frame
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    i=np.searchsorted(f,frame)
    if frame>349:
        roi=np.zeros_like(gray)
        cv2.circle(roi,(round(w*off.right_hip_x.iat[i-1]),round(h*off.right_hip_y.iat[i-1])),35,255,-1)
        pts=cv2.goodFeaturesToTrack(prev,50,.01,3,mask=roi)
        nxt,ok1,_=cv2.calcOpticalFlowPyrLK(prev,gray,pts,None)
        back,ok2,_=cv2.calcOpticalFlowPyrLK(gray,prev,nxt,None)
        keep=(ok1.ravel()>0)&(ok2.ravel()>0)&(np.linalg.norm((back-pts)[:,0],axis=1)<=1)
        assert keep.sum()>=3,(frame,keep.sum(),len(pts))
        dy=np.median((nxt-pts)[keep,0,1]);opt[i]=opt[i-1]+dy
        rows.append([frame,keep.sum(),dy,opt[i],off.right_hip_y.iat[i]*h])
    prev=gray
cap.release()
flow=pd.DataFrame(rows,columns=['frame','n','dy','flow_y','pose_y']);flow.to_csv(dest/'flow.csv',index=False);print(flow.head().round(2))
def vals(df):
    get=lambda name:br.interpolate_column(df,name)
    d=br.detect_contacts(q,'right')[2]
    return np.stack([d*(get('right_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2),get('right_heel_y')-get('right_hip_y'),get('right_foot_index_y')-get('right_hip_y')])
cal=vals(q); med=np.median(cal,axis=1)[:,None];iqr=np.maximum(np.ptp(np.percentile(cal,[25,75],axis=1),axis=0),1e-6)[:,None]
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(3,2,figsize=(11,9),layout='constrained')
modeldata=[];picks=[]
for mode,end,label,color in [('base',349,'기존 엉덩이','#526975'),('main',353,'F353까지 보정','#ae5022'),('extended',360,'F360까지 연장','#06857e')]:
    pose=off.copy();use=(f>=350)&(f<=end);pose.loc[use,'right_hip_y']=opt[use]/h
    terms=(vals(pose)-med)/iqr*np.array([.62,.25,.13])[:,None]
    total=terms.sum(0);smooth=savgol_filter(total,9,2)
    if mode=='base':
        saved=pd.read_csv(out/'s10_four_frame_off/signals.csv').query('mode=="off_fixed" and side=="right"')
        assert np.allclose(saved.smooth,smooth)
    loc=find_peaks(smooth)[0];dist=find_peaks(smooth,distance=round(.55*33))[0];pk=find_peaks(smooth,distance=round(.55*33),prominence=.35)[0]
    dt=np.diff(pk)/33;valid=pk[:-1][(.45<=dt)&(dt<=1.2)]
    cand=f[valid];window=(f>=341)&(f<=366);zoom=(f>=347)&(f<=358)
    print(mode,'raw',f[np.intersect1d(find_peaks(total)[0],np.flatnonzero(zoom))],'local',f[loc[zoom[loc]]],'distance',f[dist[zoom[dist]]],'final',cand[(cand>=341)&(cand<=366)])
    picks.extend((mode,f[n],n in dist,n in pk,n in valid) for n in loc)
    modeldata.extend((mode,f[i],terms[1,i],terms[2,i],total[i],smooth[i]) for i in range(len(f)))
    for ax,data,title in zip(axes.flat,[pose.right_hip_y*h,terms[1],terms[2],total,smooth,smooth],['오른쪽 엉덩이 y (px)','뒤꿈치 수직 원점수','발끝 수직 원점수','평활 전 총점','9프레임 평활 총점','최종 후보 (원)']):
        region=window if ax==axes.flat[-1] else zoom
        ax.plot(f[region],data[region],marker='.',color=color,label=label,ls='--' if mode=='extended' else '-');ax.set_title(title)
        ax.axvspan(350,353,alpha=.035,color='grey')
        if ax==axes.flat[-1]:
            ind=valid[window[valid]];ax.scatter(f[ind],data[ind],s=50,facecolors='none',edgecolors=color)
axes.flat[0].invert_yaxis();fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=3);fig.supxlabel('영상 프레임');fig.savefig(dest/'comparison.png',dpi=155)
pd.DataFrame(picks,columns=['mode','frame','distance','prominence','final']).to_csv(dest/'picks.csv',index=False)
res=pd.DataFrame(modeldata,columns=['mode','frame','heel','toe','total','smooth']);res.to_csv(dest/'scores.csv',index=False);print(res.query('351<=frame<=354').round(3).to_string(index=False))
# Final score on the right contact under study.
gt=pd.read_csv(out/'multi_open_event_scores.csv').query('subject=="Subj10" and run==99 and side=="right"').video_clock_s.to_numpy();ts=p.source_time_s.to_numpy();ref=gt[np.argmin(abs(gt-ts[np.searchsorted(f,351)]))]
print('errors',[(n,round(1000*(ts[np.searchsorted(f,n)]-ref),1)) for n in [343,351,352,353,354,365]])
