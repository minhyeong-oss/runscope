from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image,ImageDraw
out=Path(__file__).resolve().parent
root=out.parents[2]
d=pd.read_csv(out.parent/'speed34_prescore.csv').set_index('source_row')
ids=[167,171,173,175,346,352]
tiles={}; previews=[]
for n in ids:
 r=d.loc[n];s=r.subject
 assert (s,r.run,r.side)==(('Subj07',63,'right') if n in ids[:4] else ('Subj10',63,'left'))
 p=pd.read_csv(root/f'experiments/boundary_regression_v1/artifacts/raw_pose/{s}_run63_side_10s_to_22s_mediapipe.csv')
 clk=p.source_time_s.to_numpy();mid=np.argmin(abs(clk-r.R));ii=np.arange(mid-5,mid+5)
 joints=['hip','knee','ankle','heel','foot_index']
 sides=[('left' if r.side=='right' else 'right'),r.side]
 xy=np.stack([p.loc[ii,[f'{leg}_{j}_{a}' for j in joints for a in 'xy']].to_numpy().reshape(-1,5,2) for leg in sides],axis=1)
 cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/{s}/run_63_side_anonymized.avi'))
 fs=p.source_frame_index.to_numpy()[ii];assert (np.diff(fs)==1).all()
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(fs[0]));frames=[]
 for f in fs:
    ok,b=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1==f
    frames.append(b)
 cap.release()
 h,w=frames[0].shape[:2]
 points=xy*[w,h];box=points.reshape(-1,2)
 x0,y0=np.maximum(np.nanmin(box,axis=0)-[25,10],[0,0]).astype(int)
 x1,y1=np.minimum(np.nanmax(box,axis=0)+[25,20],[w,h]).astype(int)
 imseq=[]
 for k,(b,pts) in enumerate(zip(frames,points)):
    raw=b.copy()
    for leg,color in zip(pts,[(220,120,205),(10,235,255)]):
        for a,z in [(0,1),(1,2),(2,3),(3,4),(4,2)]:
            if np.isfinite(leg[[a,z]]).all():cv2.line(b,tuple(leg[a].astype(int)),tuple(leg[z].astype(int)),color,2,cv2.LINE_AA)
    pair=np.hstack([v[y0:y1,x0:x1] for v in [raw,b]])
    im=Image.fromarray(cv2.cvtColor(pair,cv2.COLOR_BGR2RGB));im.thumbnail((510,195))
    tile=Image.new('RGB',(520,224),'#192633');tile.paste(im,((520-im.width)//2,24))
    txt=f'{s[-2:]} #{n}  F{fs[k]+1}   {1000*(clk[ii[k]]-r.R):+.0f}ms   H={-r.advance:.0f}ms'
    if k==np.argmin(abs(clk[ii]-r.H)):txt+=' [H]'
    if k==5:txt+=' [R]'
    ImageDraw.Draw(tile).text((8,5),txt,fill='white')
    imseq.append(tile)
 tiles[n]=imseq
 sel=range(2,7)
 strip=Image.new('RGB',(300*len(sel),130),'white')
 for j,k in enumerate(sel):strip.paste(imseq[k].resize((300,130)),(j*300,0))
 previews.append(strip)
 # Report adjacent pose changes intersecting the prediction interval
 for k in range(1,len(ii)):
    if clk[ii[k]]>=r.H and clk[ii[k-1]]<=r.R:
        dx=100*(xy[k,:,3,0]-xy[k-1,:,3,0])
        print(n,fs[k]+1,'heel target/other',dx[::-1].round(1))
sheet=Image.new('RGB',(1500,130*6))
for j,im in enumerate(previews):sheet.paste(im,(0,130*j))
sheet.save(out/'frames.jpg')
# Single animation keeps all six in lockstep relative to the nearest Ridge frame.
anim=[]
for k in range(10):
    im=Image.new('RGB',(1040,224*4),'#192633')
    for j,n in enumerate(ids):im.paste(tiles[n][k],((j>=4)*520,(j if j<4 else j-4)*224))
    anim.append(im)
anim[0].save(out/'comparison.gif',save_all=True,append_images=anim[1:],duration=240,loop=0)
# Verify archived scoring only after building the video comparison.
sc=pd.read_csv(out.parent/'matched_early_roster.csv').set_index('source_row')
assert sc.loc[ids,'group'].tolist()==['gain']*4+['loss']*2
