from pathlib import Path
import cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw
out=Path(__file__).resolve().parent;root=out.parents[3]
d=pd.read_csv(out.parent/'prescore.csv').query('switch')
assert len(d)==13 and not set(d.subject)&{'Subj04','Subj11'}
w=pd.read_csv(root/'work/dev_pose_warning/video_intervals.csv')
tiles={};strips={};rows=[]
for r in d.itertuples():
 s=r.subject;n=r.source_row
 p=pd.read_csv(root/f'experiments/boundary_regression_v1/artifacts/raw_pose/{s}_run{r.run}_side_10s_to_22s_mediapipe.csv')
 clk=p.source_time_s.to_numpy();fr=p.source_frame_index.to_numpy()
 candidates=set()
 for ev in w[(w.subject==s)&(w.run==r.run)].itertuples(): candidates.update(range(ev.start_frame_0,ev.end_frame_0))
 hits=[i for i in range(len(clk)-1) if fr[i] in candidates and r.H-1e-9<=(clk[i]+clk[i+1])/2<=r.R+1e-9]
 assert hits
 anchor=hits[0];half=max(5,int(np.ceil((r.R-r.H)*33))+2);ii=np.arange(anchor-half,anchor+half+2)
 ii=ii[(ii>=0)&(ii<len(p))]
 xy=np.stack([p.loc[ii,[f'{leg}_{j}_{a}' for j in ('hip','knee','ankle','heel','foot_index') for a in 'xy']].to_numpy().reshape(-1,5,2) for leg in ('right','left')],axis=1)
 assert r.side=='left'
 cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/{s}/run_{r.run}_side_anonymized.avi'))
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(fr[ii[0]]));frames=[]
 for i in ii:
    ok,b=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1==fr[i];frames.append(b)
 cap.release();h,width=b.shape[:2];pts=xy*[width,h];box=pts.reshape(-1,2)
 x0,y0=np.maximum(np.nanmin(box,axis=0)-[32,10],0).astype(int);x1,y1=np.minimum(np.nanmax(box,axis=0)+[32,22],[width,h]).astype(int)
 local={}
 for k,(i,b) in enumerate(zip(ii,frames)):
    raw=b.copy()
    for leg,col in zip(pts[k],[(220,120,205),(10,235,255)]):
        for a,z in [(0,1),(1,2),(2,3),(3,4),(4,2)]:
            if np.isfinite(leg[[a,z]]).all():cv2.line(b,tuple(leg[a].astype(int)),tuple(leg[z].astype(int)),col,2,cv2.LINE_AA)
    img=Image.fromarray(cv2.cvtColor(np.hstack([v[y0:y1,x0:x1] for v in [raw,b]]),cv2.COLOR_BGR2RGB));img.thumbnail((470,166))
    tile=Image.new('RGB',(480,192),'#1b2631');tile.paste(img,((480-img.width)//2,23))
    label=' WARN' if i in hits or i-1 in hits else ''
    ImageDraw.Draw(tile).text((6,4),f'{s[-2:]} run{r.run} #{n}  F{fr[i]+1}  H{1000*(clk[i]-r.H):+.0f}ms  R{1000*(clk[i]-r.R):+.0f}ms'+label,fill='orange' if label else 'white')
    local[i-anchor]=tile
 tiles[n]=local
 for i in hits:
    t=(clk[i]+clk[i+1])/2
    delta=(xy[i+1-ii[0],:,3,0]-xy[i-ii[0],:,3,0])*100
    rows.append(dict(source_row=n,subject=s,run=r.run,F1=fr[i]+1,F2=fr[i+1]+1,after_H=(t-r.H)*1000,before_R=(r.R-t)*1000,left_dx=delta[1],right_dx=delta[0]))
 strip=Image.new('RGB',(480*4,192))
 for k in range(4):strip.paste(local.get(k-1,Image.new("RGB",(480,192))),(480*k,0))
 strips[n]=strip
res=pd.DataFrame(rows);res.to_csv(out/'prescore_timing.csv',index=False)
sc=pd.read_csv(out.parent/'scored.csv',usecols=['source_row','gain','loss'])
sel=res.merge(sc,on='source_row').query('gain or loss').sort_values(['gain','source_row'],ascending=[False,True])
print(sel.round(1).to_string(index=False))
gs=[sel.loc[sel[c],'source_row'].drop_duplicates().tolist() for c in ['gain','loss']]
assert list(map(len,gs))==[5,3]
for ix,group in enumerate(gs):
 sh=Image.new('RGB',(1920,192*len(group)))
 for j,n in enumerate(group):sh.paste(strips[n],(0,j*192))
 sh.save(out/f'frames{ix}.jpg')
anim=[]
for k in range(-5,7):
 im=Image.new('RGB',(960,192*5+24),'#1b2631');dr=ImageDraw.Draw(im);dr.text((8,4),'RECOVERED (5)',fill='white');dr.text((488,4),'NEWLY MISSED (3)',fill='white')
 for ix,group in enumerate(gs):
    for j,n in enumerate(group):im.paste(tiles[n].get(k,Image.new("RGB",(480,192))),(480*ix,24+192*j))
 anim.append(im)
anim[0].save(out/'comparison.gif',save_all=True,append_images=anim[1:],loop=0,duration=240)
