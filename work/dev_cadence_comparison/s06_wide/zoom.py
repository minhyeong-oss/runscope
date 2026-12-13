from PIL import Image,ImageDraw
import cv2,pandas as pd
from pathlib import Path
d=Path.cwd()
cap=cv2.VideoCapture(str(d.parents[2]/'data/twente_rgb/side_running/Videos_anonymized/Subj06/run_99_side_anonymized.avi'))
for group,tab in pd.read_csv('key.csv').groupby(lambda x:x//2):
 s=Image.new('RGB',(5*200,4*105),'white')
 for j,r in enumerate(tab.itertuples()):
  cap.set(0 if False else cv2.CAP_PROP_POS_FRAMES,r.start+5)
  for k in range(10):
   ok,b=cap.read();img=cv2.resize(b[770:920,420:780],(200,83));x=k%5*200;y=(j*2+k//5)*105;s.paste(Image.fromarray(img[:,:,::-1]),(x,y))
   ImageDraw.Draw(s).text((x,y+83),f'{r.clip}{k+6}',fill='black')
 s.save(f'z{group}.jpg',quality=95)
