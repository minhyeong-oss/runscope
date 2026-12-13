from pathlib import Path
import cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw
d=Path(__file__).resolve().parent
cap=cv2.VideoCapture(str(d.parents[2]/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
t=pd.read_csv(d.parent/'s10_gap_transfer/trajectory.csv').query('clip in [475,641,684]').copy()
def frame(n):
 cap.set(1,n-1);ok,b=cap.read();assert ok and round(cap.get(1))==n;return b
if __name__=='__main__':
 for c,g in t.groupby('clip'):
  s=Image.new('RGB',(2*335,4*133),'white')
  for j,r in enumerate(g.itertuples()):
   x=j%2*335;y=j//2*133
   p=Image.fromarray(frame(r.frame)[755:855,r.x-220:r.x+70,::-1]);s.paste(p,(x+35,y+14));dr=ImageDraw.Draw(s);dr.text((x,y),str(r.frame),fill='black')
   for a in range(0,281,20):dr.line((x+35+a,y+114,x+35+a,y+118),fill='black');dr.text((x+30+a,y+119),str(a),fill='black')
   for b in range(5,100,10):dr.line((x+30,y+14+b,x+35,y+14+b),fill='black');dr.text((x+4,y+9+b),str(755+b),fill='black')
  s.save(d/f'raw{c}.png')
