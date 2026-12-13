from ref import *
old=d.parent/'s06_sole_auto'
clips=pd.read_csv(d.parent/'s06_wide/locked.csv',usecols=['clip','start','slow'])
g=pd.read_csv(old/'gap.csv')
# Heel-side outsole patch landmark in the separate visual reference stride, in detail.jpg coordinates.
seed=[(145,23),(119,52),(83,68),(70,77),(68,87),(81,90),(94,89),(125,89),(148,88),(178,87),(202,75)]
raw={}
cap.set(1,330)
for n in range(331,727):
 ok,b=cap.read();assert ok and round(cap.get(1))==n
 raw[n]=cv2.cvtColor(b[620:948,290:1190],cv2.COLOR_BGR2GRAY)
bg=np.median(list(raw.values())[::5],axis=0).astype(np.float32)
def appearance(n):
 return cv2.GaussianBlur((raw[n].astype(np.float32)-bg),(5,5),1.2)
refs=[]
for ix,(xx,yy) in enumerate(seed):
 n=341+ix;x=int(475+2*xx-290);y=round(760+yy/0.75-620)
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
  x+=290;y+=620;gap=m*x+b-y if valid else np.nan
  rr.append([r.clip,n,x,y,j+341,v,valid,gap]);rows.append(rr[-1])
 near=np.array([a[-1]<=3 for a in rr]);hits=np.flatnonzero(near[:-1]&near[1:])
 calls.append([r.clip,ns[hits[0]] if len(hits) else np.nan])
pd.DataFrame(rows,columns=['clip','frame','x','y','ref','corr','accepted','gap']).to_csv(d/'trajectory.csv',index=False)
pd.DataFrame(calls,columns=['clip','new']).to_csv(d/'locked.csv',index=False)
print(calls)
