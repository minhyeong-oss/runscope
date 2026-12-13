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
dest=out/'shoe_compare';dest.mkdir(exist_ok=True)
pr=pd.read_csv(out/'first_shoe_separation_candidates.csv')
dest=out/'two_shoe_identity';dest.mkdir(exist_ok=True)
dec=pd.read_csv(out/'direction_after_overlap/video_decisions.csv')
movies=[];rows=[]
for sub,opening,side,t in [('Subj08',423,'right',17),('Subj10',382,'left',19)]:
    p=pd.read_csv(br.POSE_ROOT/f'{sub}_run99_side_10s_to_22s_mediapipe.csv')
    f=p.source_frame_index.to_numpy()+1; i=np.searchsorted(f,opening)
    tr=tracks.query('subject==@sub and run==99');v=votes.query('subject==@sub and run==99')
    cont=tr.continuous.to_numpy(bool);at=np.searchsorted(v.frame,f,'right')-1;k=at.clip(min=0)
    gap=(v.swap-v.keep).to_numpy()[k];mask=(at>=0)&(abs(gap)>=t)&((gap>0)^cont[np.searchsorted(f,v.frame)][k]^cont)
    for row in dec.query('subject==@sub and keep==False').itertuples():mask[(f>=row.start)&(f<=row.end)]=False
    cap=cv2.VideoCapture(str(out.parents[1]/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_99_side_anonymized.avi'))
    wh=np.array([cap.get(3),cap.get(4)])
    pts=np.stack([p[[f'{s}_{j}_{c}' for j in ['knee','ankle','heel','foot_index'] for c in 'xy']].to_numpy().reshape(-1,4,2)*wh for s in ['left','right']],axis=1)
    shoex=pts[:,:,2:,0];sep=(shoex[:,0].max(1)<shoex[:,1].min(1))|(shoex[:,1].max(1)<shoex[:,0].min(1))
    end=np.flatnonzero(sep[:i])[-1]; pre=np.arange(end-2,end+1);post=np.arange(i,i+3)
    assert sep[pre].all() and sep[post].all()
    ids=np.arange(i-12,i+10); assert min(pre)>=min(ids)
    leg=int(side=='right');other=1-leg
    hip=(p.left_hip_x+p.right_hip_x).to_numpy()*wh[0]/2
    direction=br.detect_contacts(p,side)[2];curves=direction*(pts[ids,:,2,0]-hip[ids,None]);m=abs(curves).max()
    xy=pts[ids];lo=np.maximum(0,xy.min(axis=(0,1,2))-30).astype(int);hi=np.minimum(wh,xy.max(axis=(0,1,2))+30).astype(int)
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(f[ids[0]]-1));seq=[];data={}
    for h,n in enumerate(ids):
        ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==f[n]
        rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB);lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB)
        S=[]
        for knee,ankle,heel,toe in pts[n]:
            feat=[]
            for a,b in [(heel,toe),(ankle,.65*ankle+.35*knee)]:
                x,y=np.rint((a+b)/2).astype(int);r=max(2,round(.15*np.linalg.norm(b-a)))
                patch=lab[y-r:y+r+1,x-r:x+r+1];feat.append(np.median(patch,axis=(0,1)))
            vec=knee-ankle;S.append((feat,vec/np.linalg.norm(vec),np.linalg.norm(vec)))
        data[n]=S
        canvas=Image.new('RGB',(680,328),'#182431');d=ImageDraw.Draw(canvas)
        d.text((6,4),f'{sub} {side}   F{f[n]}   relative {n-i:+d}   L orange / R cyan',fill='white')
        for col,name in enumerate(['Original','Base','Direction']):
            view=rgb.copy()
            if col:
                for l,color in enumerate([(244,155,36),(0,209,215)]):
                    coords=pts[n,1-l if col==2 and mask[n] else l].round().astype(int)
                    cv2.polylines(view,[coords],False,color,2);cv2.circle(view,tuple(coords[2]),5,color,-1)
            im=Image.fromarray(view[lo[1]:hi[1],lo[0]:hi[0]]);im.thumbnail((222,178));canvas.paste(im,(226*col,41));d.text((226*col+5,23),name,fill='white')
        for ci,title in enumerate(['Base','Direction']):
            yy=245+ci*51;d.text((2,yy-8),title,fill='white')
            for l,color in enumerate(['orange','cyan']):
                vals=np.where(mask[ids] & bool(ci),curves[:,1-l],curves[:,l])
                d.line([(70+j*28,yy-21*val/m) for j,val in enumerate(vals)],fill=color,width=2)
        d.line((70+h*28,220,70+h*28,323),fill='white');seq.append(canvas)
    movies.append(seq);cap.release()
    for swapped in [False,True]:
        errors=[]
        for n in pre:
            for j in post:
                a=data[n][leg^int(mask[n])];b=data[j][leg^int(swapped)]
                errors.append([*np.linalg.norm(np.array(a[0])-b[0],axis=1),np.rad2deg(np.arccos(np.clip(a[1]@b[1],-1,1))),abs(a[2]-b[2])])
        rows.append([sub,f[pre[0]],f[end],opening,swapped,*np.median(errors,axis=0)])
merged=[]
for a,b in zip(*movies):
    im=Image.new('RGB',(1360,328));im.paste(a);im.paste(b,(680,0));merged.append(im)
merged[0].save(dest/'comparison.gif',save_all=True,append_images=merged[1:],duration=320,loop=0)
sheet=Image.new('RGB',(1360,328*4))
for row,k in enumerate([6,10,13,16]):sheet.paste(merged[k],(0,row*328))
sheet.save(dest/'comparison.jpg')
df=pd.DataFrame(rows,columns='subject pre_first pre_last post_first exchanged shoe_lab shin_lab shin_angle_deg shin_length_px'.split());df.to_csv(dest/'video_only.csv',index=False);print(df.round(1).to_string(index=False))
