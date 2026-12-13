from seed import *
clips=pd.read_csv(d.parent/'s10_slow_other/video_calls.csv',usecols=['start','call']).iloc[1:].rename(columns={'start':'clip','call':'slow'})
clips['start']=clips.slow.astype(int)-8
g=pd.read_csv(d/'gap.csv')
seed=[(248,64),(217,79),(186,86),(177,94),(180,94),(198,96),(219,96),(246,96),(268,95)]
raw={}
cap.set(1,330)
for n in range(331,727):
 ok,b=cap.read();assert ok and round(cap.get(1))==n
 raw[n]=cv2.cvtColor(b[570:898,440:1460],cv2.COLOR_BGR2GRAY)
bg=np.median(list(raw.values())[::5],axis=0).astype(np.float32)
def appearance(n):
 return cv2.GaussianBlur((raw[n].astype(np.float32)-bg),(5,5),1.2)
refs=[]
for ix,(xx,yy) in enumerate(seed):
 n=350+ix;x=int(560+2*xx-440);y=round(650+2*yy-570)
 # Snap the reference landmark to the local lower sole edge inside a narrow vertical interval.
 f=cv2.GaussianBlur(raw[n],(5,5),1).astype(float)
 row=max(range(y-4,y+5),key=lambda k: np.mean(f[k-2,x-3:x+4]-f[k+2,x-3:x+4]))
 tpl=appearance(n)[row-85:row+12,x-120:x+35]
 refs.append((tpl,x,row))
rows=[]; calls=[]
for r in clips.itertuples():
 t=g[g['clip']==r.clip].dropna();m,b=np.polyfit(t.x,t.belt,1)
 assert np.max(np.abs(t.belt-(m*t.x+b)))<1e-6
 ns=list(range(int(r.slow),r.start+16)); states=[]
 for n in ns:
  cand=[];im=appearance(n)
  for j,(tpl,xr,yr) in enumerate(refs):
   x0=max(0,xr-120-175);x1=min(im.shape[1],xr+35+175);y0=max(0,yr-85-38);y1=min(im.shape[0],yr+12+38)
   resp=cv2.matchTemplate(im[y0:y1,x0:x1],tpl,cv2.TM_CCOEFF_NORMED);_,v,_,pt=cv2.minMaxLoc(resp)
   cand.append((x0+pt[0]+120,y0+pt[1]+85,v))
  states.append(cand)
 # Ordered matching of the same right shoe across the clip; allow repeated or skipped template poses.
 costs=np.full((len(ns),len(refs)),-np.inf);prev=np.zeros_like(costs,dtype=int)
 for i,cand in enumerate(states):
  for j,(x,y,v) in enumerate(cand):
   if i==0:costs[i,j]=v;continue
   for k in range(max(0,j-2),j+1):
    xp,yp,_=states[i-1][k]
    dx=(x-xp)-(refs[j][1]-refs[k][1]);dy=(y-yp)-(refs[j][2]-refs[k][2])
    score=costs[i-1,k]+v-.002*np.hypot(dx,dy)-.04*abs(j-k-1)
    if score>costs[i,j]:costs[i,j]=score;prev[i,j]=k
 j=int(np.argmax(costs[-1]));path=[]
 for i in reversed(range(len(ns))):path.append(j);j=prev[i,j]
 last=None;rr=[]
 for i,j in enumerate(reversed(path)):
  x,y,v=states[i][j];n=ns[i];consistent=True
  if last is not None:
   xp,yp,k=last
   consistent=np.hypot(x-xp-refs[j][1]+refs[k][1],y-yp-refs[j][2]+refs[k][2])<=40
  last=(x,y,j);valid=v>=.60 and consistent
  x+=440;y+=570;gap=m*x+b-y if valid else np.nan
  rr.append([r.clip,n,x,y,j+350,v,valid,gap]);rows.append(rr[-1])
 for tolerance in [3,5]:
  near=np.array([a[-1]<=tolerance for a in rr]);hits=np.flatnonzero(near[:-1]&near[1:])
  calls.append([r.clip,tolerance,ns[hits[0]] if len(hits) else np.nan])
pd.DataFrame(rows,columns=['clip','frame','x','y','ref','corr','accepted','gap']).to_csv(d/'trajectory.csv',index=False)
c=pd.DataFrame(calls,columns=['clip','px','candidate'])
c.to_csv(d/'locked.csv',index=False)
print(c.pivot(index='clip',columns='px',values='candidate'))
