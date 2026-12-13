"""End each uninterrupted vote-swap episode at its first visible horizontal shoe gap."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter,find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
votes=pd.read_csv(out/'multi_open_votes.csv')
tracks=pd.read_csv(out/'dev_bilateral_assignments.csv')
import cv2, json, html
from PIL import Image,ImageDraw
dest=out/'heel_patch_audit';dest.mkdir(exist_ok=True)
cases={'Subj08':[386,429,623],'Subj10':[361,383,403,424,486,507,527,549,610,631,652,674]}
rows=[];pictures=[]
for sub,frames in cases.items():
    p=pd.read_csv(br.POSE_ROOT/f'{sub}_run99_side_10s_to_22s_mediapipe.csv')
    f=p.source_frame_index.to_numpy()+1
    tr=tracks.query('subject==@sub and run==99');v=votes.query('subject==@sub and run==99')
    cont=tr.continuous.to_numpy(bool);at=np.searchsorted(v.frame,f,'right')-1;k=at.clip(min=0)
    gap=(v.swap-v.keep).to_numpy()[k];mask=(at>=0)&(abs(gap)>=(17 if sub=='Subj08' else 19))&((gap>0)^cont[np.searchsorted(f,v.frame)][k]^cont)
    cap=cv2.VideoCapture(str(out.parents[1]/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_99_side_anonymized.avi'))
    wh=np.array([cap.get(3),cap.get(4)])
    pts=np.stack([p[[f'{s}_{j}_{c}' for j in ['heel','foot_index'] for c in 'xy']].to_numpy().reshape(-1,2,2)*wh for s in ['left','right']],axis=1)
    sep=(pts[:,0,:,0].max(1)<pts[:,1,:,0].min(1))|(pts[:,1,:,0].max(1)<pts[:,0,:,0].min(1))
    side=int(sub=='Subj08')
    def read(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(f[n]-1));ok,img=cap.read();assert ok and round(cap.get(0+cv2.CAP_PROP_POS_FRAMES))==f[n];return img
    def patch(n,leg):
        a,b=pts[n,leg];x,y=np.rint((a+b)/2).astype(int);r=max(2,round(np.linalg.norm(a-b)*.15))
        return np.median(cv2.cvtColor(read(n),cv2.COLOR_BGR2LAB)[y-r:y+r+1,x-r:x+r+1],axis=(0,1))
    for fr in frames:
        i=np.searchsorted(f,fr);near=np.arange(i-4,i+5)
        cand=near[sep[near]&mask[near]]
        if not len(cand): cand=np.flatnonzero(sep&mask)
        n=cand[np.argmin(abs(cand-i))]
        start=n
        while start>0 and sep[start-1]:start-=1
        prev=np.flatnonzero(sep[:start])
        ds=[np.nan,np.nan]
        if len(prev):
            end=prev[-1];pre=np.arange(end-2,end+1);post=np.arange(start,start+3)
            if pre[0]>=0 and sep[pre].all() and sep[post].all() and np.isfinite(pts[end:start+1]).all():
                before=np.stack([patch(t,side^int(mask[t])) for t in pre])
                ds=[np.median(np.linalg.norm(before[:,None]-np.stack([patch(t,leg) for t in post])[None],axis=2)) for leg in [side,1-side]]
        img=cv2.cvtColor(read(n),cv2.COLOR_BGR2RGB)
        tile=Image.new('RGB',(440,148),'#202935');d=ImageDraw.Draw(tile)
        d.text((4,3),f'{sub} peak {fr}  inspect F{f[n]}   BASE (L) / SWAPPED (R)',fill='white')
        for ci,leg in enumerate([side,1-side]):
            x,y=pts[n,leg,0].round().astype(int);crop=Image.fromarray(img).crop((x-85,y-56,x+85,y+56)).resize((212,124))
            draw=ImageDraw.Draw(crop);draw.ellipse((99,55,113,69),outline='lime',width=1)
            tile.paste(crop,(ci*220,22))
        pictures.append(tile)
        rows.append((sub,fr,f[n],f[start],*ds,ds[0]-ds[1]))
    cap.release()
for offset in range(0,len(pictures),5):
    sheet=Image.new('RGB',(440,148*5)); 
    for i,tile in enumerate(pictures[offset:offset+5]):sheet.paste(tile,(0,i*148))
    sheet.save(dest/f'view{offset}.png')
pd.DataFrame(rows,columns=['subject','peak','inspect','open','base_color','swap_color','color_support']).to_csv(dest/'colors.csv',index=False)
