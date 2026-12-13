from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
subjects=['Subj'+x for x in ['05','06','07','08','09','10','12']]
models=['base','continuous','recheck']
sides=['left','right']
pred=[];logs=[];assignments=[]
for sub in subjects:
 for run in [63,81,99]:
    p=pd.read_csv(br.POSE_ROOT/f'{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
    cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_{run}_side_anonymized.avi'))
    wh=np.array([cap.get(3),cap.get(4)])
    raw=np.stack([p[[f'{s}_{j}_{a}' for j in ['ankle','heel','foot_index','knee'] for a in 'xy']].to_numpy().reshape(len(p),4,2)*wh for s in sides],axis=1)
    valid=np.isfinite(raw).all(axis=(1,2,3))
    pts=pd.DataFrame(raw.reshape(len(p),-1)).interpolate(limit_direction='both').to_numpy().reshape(raw.shape)
    feet=pts[:,:,:3];center=feet[:,:,1:].mean(axis=2)
    dist=np.linalg.norm(center[:,0]-center[:,1],axis=1)
    crossings=find_peaks(-dist,distance=6)[0];opens=find_peaks(dist,distance=6)[0]
    opens=[x for x in opens if x>=1 and x+1<len(p) and valid[x-1:x+2].all()]
    assert len(opens)
    anchor=opens[0]; toggles=np.zeros(len(p),bool)
    for c in crossings:
        if c<5 or c+5>=len(p):continue
        l,r=c-2,c+2
        va=(feet[l]-feet[l-2])/2;vb=(feet[r+2]-feet[r])/2
        def cost(b,v):
            move=b-feet[l]
            return sum(np.linalg.norm(move-4*velocity,axis=-1).sum() for velocity in (va,v))
        toggles[c+1]=cost(feet[r,::-1],vb[::-1])<cost(feet[r],vb)
    cont=np.cumsum(toggles)%2
    cont^=cont[anchor].item()
    # Color descriptors of shoe and lower shin; comparison against the initial separated feet.
    desc={};needed=set(int(z) for x in opens for z in [x-1,x,x+1])
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(p.source_frame_index.iloc[0]))
    for i in range(len(p)):
        ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==p.source_frame_index.iloc[i]+1
        if i not in needed:continue
        features=[]
        for ankle,heel,toe,knee in pts[i]:
            parts=[]
            for start,end in [(heel,toe),(ankle,.65*ankle+.35*knee)]:
                loc=(start+end)/2
                radius=max(2,int(np.linalg.norm(end-start)*.20))
                x,y=np.rint(loc).astype(int)
                x=int(np.clip(x,radius,img.shape[1]-radius-1));y=int(np.clip(y,radius,img.shape[0]-radius-1))
                patch=cv2.cvtColor(img[y-radius:y+radius+1,x-radius:x+radius+1],cv2.COLOR_BGR2LAB)
                hist=[np.histogram(ch,bins=12,range=(0,256))[0] for ch in cv2.split(patch)]
                parts.append(np.sqrt(np.array(hist)/patch[:,:,0].size))
            features.append(parts)
        desc[i]=np.array(features)
    cap.release()
    def look(i):return np.mean([desc[j] for j in [i-1,i,i+1]],axis=0)
    gallery={i:look(i) for i in opens}
    correction=0;re=cont.copy()
    for i in range(anchor,len(p)):
        if i in gallery:
            ref=[v for k,v in gallery.items() if abs(i-k)>1.2*33+2]
            v=gallery[i]
            margins=np.array([np.linalg.norm(t-v)-np.linalg.norm(t-v[::-1]) for t in ref])
            keep=int((margins<0).sum());swap=int((margins>0).sum())
            # Equal votes: keep the raw pose labels at this opening.
            correction=int(swap>keep)^int(cont[i])
            logs.append((sub,run,int(p.source_frame_index.iloc[i])+1,i==anchor,keep,swap,int((margins==0).sum()),swap>keep))
        re[i]=cont[i]^correction
    assignments.append(pd.DataFrame(dict(subject=sub,run=run,frame=p.source_frame_index+1,multi=re)))
    for name,mask in [('multi',re.astype(bool))]:
        q=p.copy()
        for j in ['knee','ankle','heel','foot_index']:
            for a in ['x','y','z','visibility']:
                cols=[f'{s}_{j}_{a}' for s in sides]
                q.loc[mask,cols]=p.loc[mask,cols[::-1]].to_numpy()
        for s in sides:
            peaks=br.detect_contacts(q,s)[0];period=np.diff(peaks)/33
            for i in peaks[:-1][(.45<=period)&(period<=1.20)]:
                pred.append([sub,run,s,name,i,p.source_time_s.iloc[i]])
p=pd.DataFrame(pred,columns=['subject','run','side','model','window_index_0based','time'])
p.to_csv(out/'multi_open_candidates.csv',index=False)
pd.DataFrame(logs,columns=['subject','run','frame','first','keep','swap','ties','swapped']).to_csv(out/'multi_open_votes.csv',index=False)
pd.concat(assignments).to_csv(out/'multi_open_assignment.csv',index=False)
