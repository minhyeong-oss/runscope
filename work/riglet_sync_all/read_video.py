from pathlib import Path
import json,cv2,numpy as np
from scipy.ndimage import median_filter
from PIL import Image, ImageDraw
from concurrent.futures import ThreadPoolExecutor
out=Path(__file__).resolve().parent
tmp=Path('/tmp/rigsessions')
def plate(bg):
 h,w=bg.shape[:2]
 hsv=cv2.cvtColor(bg,cv2.COLOR_BGR2HSV); mask=cv2.inRange(hsv,np.uint8([77,25,25]),np.uint8([139,255,174]))
 mask[:int(h*.52)]=0
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,11),np.uint8))
 cnts=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
 boxes=[(cv2.contourArea(c),cv2.boundingRect(c)) for c in cnts]
 boxes=[b for b in boxes if b[1][2]>25 and b[1][2]>1.4*b[1][3]]
 if not boxes:return (0,0,0,0)
 return max(boxes)[1]
def read(s):
 key=s['sub']+'_'+str(s['session']);bg=cv2.imread(str(tmp/(key+'.jpg')))
 if bg is None:return []
 x,y,w,h=plate(bg)
 if not w:return []
 # Include a margin around the plate. Read the settled shoe from its persistence across consecutive frames.
 x0=max(x-30,0);y0=max(y-25,0);x1=min(bg.shape[1],x+w+30);y1=min(bg.shape[0],y+h+22)
 ref=bg[y0:y1,x0:x1].astype(np.int16)
 results=[]
 for row in s['chosen']:
  trial=row['trial']; name=key+'_'+str(trial);idx=[];pix=[]
  with np.load(tmp/(name+'.npz')) as bundle:
   for k in bundle.files:
    im=cv2.imdecode(bundle[k],cv2.IMREAD_COLOR);idx.append(int(k));pix.append(im[y0:y1,x0:x1])
  pix=np.array(pix); diff=np.max(np.abs(pix.astype('int16')-ref),axis=3)
  # A true planted shoe creates a stationary foreground patch over the plate.
  fg=diff>26;fg[pix.mean((1,2,3))<14]=False
  gate=np.zeros(ref.shape[:2],bool);gate[y-y0:y+h-y0+6,x-x0:x+w-x0]=True
  best=None
  for t in range(3,len(pix)-9):
   persist=fg[t:t+8].sum(axis=0)>=7
   persist &= gate
   onset=(~fg[t-3]) & persist
   score=cv2.boxFilter(onset.astype('float32'),-1,(25,8),normalize=False)
   val=score.max()
   if best is None or val>best[0]:best=(val,t,np.unravel_index(score.argmax(),score.shape))
  if not best:continue
  val,t,(py,px)=best
  # save a contact strip to review without numerical force times or errors
  imout=Image.new('RGB',(7*104,64))
  for col,d in enumerate([-6,-4,-2,0,2,4,6]):
   ii=np.clip(t+d,0,len(idx)-1)
   with np.load(tmp/(name+'.npz')) as bundle:im=cv2.imdecode(bundle[str(idx[ii])],1)
   xx=int(np.clip(px+x0-68,0,bg.shape[1]-136));yy=int(np.clip(py+y0-55,0,bg.shape[0]-78))
   imout.paste(Image.fromarray(im[yy:yy+78,xx:xx+136,::-1]).resize((104,64)),(col*104,0))
  imout.save(tmp/(name+'.jpg'))
  results.append(dict(key=key,trial=trial,frame=idx[t],score=float(val),x=int(px+x0),y=int(py+y0)))
 return results
if __name__=='__main__':
 import sys
 rows=json.loads((out/'inventory.json').read_text());done=json.loads((tmp/'reads.json').read_text()) if (tmp/'reads.json').exists() else {}
 with ThreadPoolExecutor(3) as pool:
  todo=[s for s in rows if s['sub']+'_'+str(s['session']) not in done]
  for s,res in zip(todo,pool.map(read,todo)):
   done[s['sub']+'_'+str(s['session'])]=res
 (tmp/'reads.json').write_text(json.dumps(done))
 for i in range(0,len(rows),4):
  sh=Image.new('RGB',(805,64*16),'white');dr=ImageDraw.Draw(sh);n=0
  for s in rows[i:i+4]:
   for r in done.get(s['sub']+'_'+str(s['session']),[]):
    name=r['key']+'_'+str(r['trial']);sh.paste(Image.open(tmp/(name+'.jpg')),(76,64*n));dr.text((0,n*64+20),name,fill='black');n+=1
  sh.crop((0,0,805,max(1,n*64))).save(tmp/f'page{i//4}.jpg')
