from pathlib import Path
import cv2,numpy as np,pandas as pd
from scipy.stats import theilslopes
d=Path(__file__).resolve().parent; root=d.parents[2]
clips=pd.read_csv(d.parent/'s10_slow_other/video_calls.csv',usecols=['start','call']).iloc[1:].rename(columns={'start':'clip','call':'slow'})
clips['start']=clips.slow.astype(int)-8
pose=pd.read_csv(root/'experiments/boundary_regression_v1/artifacts/raw_pose/Subj10_run99_side_10s_to_22s_mediapipe.csv').set_index('source_frame_index')
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
# Belt-coordinate and sole-edge estimates are image-space proxies. Use the other clips' late stance images
# to estimate the load-bearing surface. No contact labels, candidate timings or force in this process.
imgs={};cap.set(1,330)
for n in range(331,727):
 ok,b=cap.read();assert ok and round(cap.get(1))==n
 imgs[n]=cv2.cvtColor(b[650:940,250:1250],cv2.COLOR_BGR2GRAY)
bg=np.median([imgs[i] for i in range(331,727,4)],axis=0).astype('float32')
def contour(n):
 p=pose.loc[n-1];x0,x1=np.array([p.right_foot_index_x,p.right_heel_x])*1920-250
 y0,y1=np.array([p.right_foot_index_y,p.right_heel_y])*1088-650
 if not x1>x0+10:return np.nan,np.nan
 im=imgs[n].astype('float32'); delta=cv2.GaussianBlur(im-bg,(5,5),1.2)
 # Follow the light sole against the belt. Limit the contour to a pose-guided corridor.
 yy,xx=np.indices(im.shape); line=y0+(y1-y0)*np.clip((xx-x0)/(x1-x0),0,1)
 # A white midsole and a dark outsole can both move against a textured belt.
 # Keep the lowermost supported horizontal edge; largest bright component can be the shin.
 fg=cv2.GaussianBlur(im,(5,5),1.5)
 step=fg[:-6]-fg[6:]; ref=bg[:-6]-bg[6:]
 edge=np.zeros_like(im,dtype=bool)
 edge[3:-3]=(step>6)&(step-ref>4)
 edge &= (xx>=x0-50)&(xx<=x1+65)&(yy>=line-12)&(yy<=line+90)&(yy<255)
 support=cv2.boxFilter(edge.astype('float32'),-1,(15,5),normalize=False)
 y,x=np.where(edge & (support>=20))
 if not len(x):return np.nan,np.nan
 h=np.percentile(y,98);return np.median(x[y>=h])+250,h+650
rows=[]
for r in clips.itertuples():
 for n in range(int(r.slow),r.start+16):
  x,y=contour(n);rows.append([r.clip,n,n-r.start,x,y])
t=pd.DataFrame(rows,columns=['clip','frame','local','x','y'])
calls=[]
for r in clips.itertuples():
 anchors=t[(t['clip']!=r.clip)&(t.local>=13)].dropna(subset=["x","y"])
 slope=float(np.clip(theilslopes(anchors.y,anchors.x).slope,-.03,.03));inter=np.median(anchors.y-slope*anchors.x)
 ix=t['clip']==r.clip;t.loc[ix,'belt']=inter+slope*t.loc[ix,'x'];t.loc[ix,'gap']=t.loc[ix,'belt']-t.loc[ix,'y']
 g=t[ix];near=g.gap.le(3);stable=near & near.shift(-1,fill_value=False);calls.append([r.clip,g.loc[stable,'frame'].min()])
t.to_csv(d/'gap.csv',index=False);pd.DataFrame(calls,columns=['clip','auto']).to_csv(d/'auto_locked.csv',index=False)
print(t.pivot(index='clip',columns='local',values='gap').round().to_string());print(calls)
