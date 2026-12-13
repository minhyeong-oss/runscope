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
# Choose frame assignments minimizing the two feet's total change of velocity.
states=np.stack([feet,feet[:,::-1]],axis=1)
cost=np.full((2,2),np.inf)
for b in range(2):
    cost[0,b]=np.linalg.norm(states[1,b]-states[0,0],axis=-1).sum()
back=np.zeros((len(pose),2,2),int)
for i in range(2,len(pose)):
    nxt=np.empty_like(cost)
    for b,c in np.ndindex(2,2):
        penalties=[np.linalg.norm(states[i,c]-2*states[i-1,b]+states[i-2,a],axis=-1).sum() for a in range(2)]
        options=cost[:,b]+penalties
        back[i,b,c]=options.argmin()
        nxt[b,c]=options.min()
    cost=nxt
path=np.zeros(len(pose),int)
path[-2:]=np.unravel_index(cost.argmin(),cost.shape)
for i in range(len(pose)-1,1,-1): path[i-2]=back[i,path[i-1],path[i]]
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
old=br.detect_contacts(pose,'left')[0];frames=pose.source_frame_index.to_numpy()+1
records=[];traces=[];offs=np.arange(-5,9)
sheets=[Image.new('RGB',(1140,255),'#172330') for _ in offs]
for col,n in enumerate([392,417,567]):
    i=np.flatnonzero(frames==n).item();assert i in old
    swap=(path!=path[i-5])
    fixed=pose.copy()
    for j in joints[1:]:
        for a in ['x','y','z','visibility']:
            cols=[f'{s}_{j}_{a}' for s in ['left','right']]
            fixed.loc[swap,cols]=pose.loc[swap,cols[::-1]].to_numpy()
    new=br.detect_contacts(fixed,'left')[0]
    l=old[old<i][-1];r=old[old>i][0]
    match=new[(new>(l+i)/2)&(new<(i+r)/2)]
    print(n,'candidates',frames[match], 'swapped relative',offs[swap[i+offs]])
    assert len(match)==1, (n,frames[new])
    z=match.item()
    sep=np.linalg.norm(feet[:,0,1:].mean(1)-feet[:,1,1:].mean(1),axis=1)
    cross=i-2+sep[i-2:i+3].argmin()
    records.append(dict(old=n,new=int(frames[z]),cross=int(frames[cross]),anchor=int(frames[i-5]),old_time=pose.source_time_s[i],new_time=pose.source_time_s[z]))
    traces.append((i,swap,cross))
    fs=i+offs;lo=np.maximum(0,pts[fs].min(axis=(0,1,2))-20).astype(int);hi=np.minimum(wh,pts[fs].max(axis=(0,1,2))+20).astype(int)
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[fs[0]]-1))
    for k,f in enumerate(fs):
        ok,raw=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==frames[f]
        ims=[]
        for corrected in [False,True]:
            img=raw.copy()
            for leg,color in [(1,(20,150,235)),(0,(250,245,10))]:
                xy=pts[f,leg].copy()
                if corrected and swap[f]:xy[1:]=pts[f,1-leg,1:]
                xy=np.rint(xy).astype(int)
                for a,b in [(0,1),(1,2),(2,3),(3,4),(4,2)]:cv2.line(img,tuple(xy[a]),tuple(xy[b]),color,2,cv2.LINE_AA)
            ims.append(img[lo[1]:hi[1],lo[0]:hi[0]])
        im=Image.fromarray(cv2.cvtColor(np.hstack(ims),cv2.COLOR_BGR2RGB));im.thumbnail((376,205))
        x=380*col;sheets[k].paste(im,(x,42));pen=ImageDraw.Draw(sheets[k])
        pen.text((x+3,2),f'F{frames[f]}   |   old peak {n}   new peak {frames[z]}',fill='white')
        pen.text((x+3,22),'BEFORE',fill='white');pen.text((x+im.width//2,22),'AFTER',fill='white')
cap.release()
result=pd.DataFrame(records);result.to_csv(out/'s11_continuity_prescore.csv',index=False)
sheets[0].save(out/'s11_continuity.gif',save_all=True,append_images=sheets[1:],duration=320,loop=0)
# Only after locking the candidate frames, assess independent sensor measurements.
m=loadmat(root/'data/twente_sensor/Subj11/locked_test_extracted/Subj11/Subj11_run_63.mat',simplify_cells=True,variable_names=['Datastr'])['Datastr']['Marker']
coords=dict(zip(m['DataLabel'],m['MarkerData']));mt=np.arange(m['MarkerData'].shape[-1])/m['FrameRate']
t=pose.source_time_s.to_numpy()-.0015
g=pd.read_csv(out/'s11r63_marker_peak.csv').set_index('frame')
def norm(a):return (a-np.nanmedian(a))/(np.nanpercentile(a,95)-np.nanpercentile(a,5))
for k,(i,swap,cross) in enumerate(traces):
    n=frames[i];idx=np.arange(cross+1,cross+5)
    for j,landmark in [('heel','heel'),('toe','foot_index')]:
        mid=(pose.left_hip_x+pose.right_hip_x)/2
        v=norm(np.array([-(pose[s+'_'+landmark+'_x']-mid) for s in ['left','right']]))
        mm=[]
        for s in 'LR':
            foot=coords[s+'CAL'][0] if j=='heel' else (coords[s+'1MT'][0]+coords[s+'5MT'][0])/2
            mm.append(np.interp(t,mt,foot-coords['SACR'][0]))
        mm=norm(np.array(mm))
        for name,vid in [('old',v[0,idx]),('new',v[swap[idx].astype(int),idx])]:
            result.loc[k,f'{j}_{name}_L']=np.mean(abs(vid-mm[0,idx]))
            result.loc[k,f'{j}_{name}_R']=np.mean(abs(vid-mm[1,idx]))
    for name in ['old','new']:result.loc[k,name+'_err_ms']=(result.loc[k,name+'_time']-.0015-g.at[n,'force_s'])*1000
print(result.round(3).to_string(index=False));result.to_csv(out/'s11_continuity_validation.csv',index=False)
