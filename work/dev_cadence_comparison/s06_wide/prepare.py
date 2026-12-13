import cv2,numpy as np,pandas as pd
from pathlib import Path
from PIL import Image,ImageDraw
d=Path(__file__).resolve().parent
cap=cv2.VideoCapture(str(d.parents[2]/'data/twente_rgb/side_running/Videos_anonymized/Subj06/run_99_side_anonymized.avi'))
# Index-only lookup for same target strides. Clip boundaries fixed in absolute video time.
starts=[359,383,407,433,479,503,531,554,579,628]
rng=np.random.default_rng(61)
rows=[]
for j,start in enumerate(rng.permutation(starts)):
 sheet=Image.new('RGB',(4*243,4*110),'white');dr=ImageDraw.Draw(sheet)
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(start)-1)
 for i in range(16):
  ok,b=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==start+i
  patch=cv2.resize(b[570:950,390:1350],(240,95),interpolation=cv2.INTER_AREA)
  x=i%4*243;y=i//4*110
  sheet.paste(Image.fromarray(patch[:,:,::-1]),(x,y));dr.text((x+2,y),str(i),fill='yellow')
  for p in range(0,240,20): dr.line((x+p,y+91,x+p,y+96),fill='orange');dr.text((x+p,y+96),str(p),fill='black')
 ident=chr(65+j);sheet.save(d/f'{ident}.jpg',quality=95);rows.append([ident,start])
pd.DataFrame(rows,columns=['clip','start']).to_csv(d/'key.csv',index=False)
