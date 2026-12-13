from pathlib import Path
import cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw
d=Path(__file__).resolve().parent; root=d.parents[2]
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj06/run_99_side_anonymized.avi'))
def frame(n):
 cap.set(1,int(n)-1);ok,b=cap.read();assert ok and round(cap.get(1))==n;return b
if __name__=='__main__':
 s=Image.new('RGB',(400*3,170*5),'white')
 for i,n in enumerate(range(340,355)):
  im=frame(n)[660:960,280:1080];im=cv2.resize(im,(400,150));x=i%3*400;y=i//3*170;s.paste(Image.fromarray(im[:,:,::-1]),(x,y));dr=ImageDraw.Draw(s);dr.text((x,y),str(n),fill='yellow')
  for a in range(0,400,20):dr.line((x+a,y+146,x+a,y+151),fill='orange');dr.text((x+a,y+152),str(a),fill='black')
  for a in range(20,145,20):dr.text((x,y+a),str(a),fill='white')
 s.save(d/'seed.jpg')
