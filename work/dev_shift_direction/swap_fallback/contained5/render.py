from pathlib import Path
import cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw
out=Path(__file__).resolve().parent;root=out.parents[3]
d=pd.read_csv(out.parent/'prescore.csv').query('switch')
ids=pd.read_csv(out.parent/'containment_prescore.csv').query('contained').source_row
d=d[d.source_row.isin(ids)]
assert set(d.source_row)=={352,445,124,323,366}
assert len(d)==5 and not set(d.subject)&{'Subj04','Subj11'}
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
    if i==np.argmin(abs(clk-r.H)):label+=' [HYBRID]'
    if i==np.argmin(abs(clk-r.R)):label+=' [RIDGE]'
    ImageDraw.Draw(tile).text((6,4),f'{s[-2:]} run{r.run} #{n}  F{fr[i]+1}  H{1000*(clk[i]-r.H):+.0f}ms  R{1000*(clk[i]-r.R):+.0f}ms'+label,fill='orange' if label else 'white')
    local[i-anchor]=tile
 tiles[n]=local
 for i in hits:
    t=(clk[i]+clk[i+1])/2
    delta=(xy[i+1-ii[0],:,3,0]-xy[i-ii[0],:,3,0])*100
    rows.append(dict(source_row=n,subject=s,run=r.run,F1=fr[i]+1,F2=fr[i+1]+1,after_H=(t-r.H)*1000,before_R=(r.R-t)*1000,left_dx=delta[1],right_dx=delta[0]))
 hidx=np.argmin(abs(clk-r.H));ridx=np.argmin(abs(clk-r.R))
 print(n,'H/R frames',fr[hidx]+1,fr[ridx]+1)
 strip=Image.new('RGB',(480*4,192))
 for k,key in enumerate([hidx-anchor,0,1,ridx-anchor]):strip.paste(local.get(key,Image.new("RGB",(480,192))),(480*k,0))
 strips[n]=strip
ids=[352,445,124,323,366]
combined=Image.new('RGB',(1920,192*5))
for j,n in enumerate(ids):combined.paste(strips[n],(0,192*j))
combined.save(out/'hybrid_warn_ridge.jpg')
anim=[]
for k in range(-5,7):
    im=Image.new('RGB',(960,576),'#1b2631')
    for n,(x,y) in zip(ids,[(0,0),(0,1),(1,0),(1,1),(1,2)]):
        im.paste(tiles[n].get(k,Image.new('RGB',(480,192),'#1b2631')),(480*x,192*y))
    anim.append(im)
anim[0].save(out/'five.gif',save_all=True,append_images=anim[1:],duration=270,loop=0)
report=pd.DataFrame(rows)
print(report.round(1).to_string(index=False))
score=pd.read_csv(out.parent/'scored.csv',usecols=['source_row','Herr','Rerr'])
report=report.merge(score,on='source_row',validate='one_to_one')
report.to_csv(out/'five.csv',index=False)
print(report[['source_row','Herr','Rerr']].round(2))
