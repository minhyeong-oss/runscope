from pathlib import Path
from PIL import Image,ImageDraw
import cv2, numpy as np,pandas as pd
d=Path(__file__).resolve().parent
cap=cv2.VideoCapture(str(d.parents[2]/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
def frame(n):
 cap.set(1,n-1);ok,b=cap.read();assert ok and round(cap.get(1))==n;return b
starts=[371,433,516,579,662]
if __name__=='__main__':
 for j,start in enumerate(starts):
  s=Image.new('RGB',(650,3*144),'white')
  for k,off in enumerate([4,6,8]):
   n=start+off; im=frame(n)[808:862,640:1240]
   im=Image.fromarray(im[:,:,::-1]).resize((600,108))
   y=k*144;s.paste(im,(42,y+8));dr=ImageDraw.Draw(s);dr.text((0,y),f'F{n}',fill='black')
   for px in range(650,1240,50):
    x=42+px-640;dr.line((x,y+115,x,y+122),fill='black');dr.text((x-6,y+123),str(px),fill='black')
   for py in range(815,860,5):
    h=y+8+(py-808)*2;dr.line((33,h,42,h),fill='black');dr.text((8,h-6),str(py),fill='black')
  s.save(d/f'raw{j}.png')
