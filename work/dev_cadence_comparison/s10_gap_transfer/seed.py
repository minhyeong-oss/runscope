from pathlib import Path
import numpy as np,pandas as pd,cv2
from PIL import Image,ImageDraw
d=Path(__file__).resolve().parent; root=d.parents[2]
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
if __name__=='__main__':
 s=Image.new('RGB',(4*300,3*135),'white')
 for i,n in enumerate(range(348,360)):
  cap.set(1,n-1);ok,b=cap.read();assert ok
  im=cv2.resize(b[650:890,560:1160],(300,120));x=i%4*300;y=i//4*135;s.paste(Image.fromarray(im[:,:,::-1]),(x,y));dr=ImageDraw.Draw(s);dr.text((x,y),str(n),fill='yellow')
  for a in range(0,300,20):dr.text((x+a,y+120),str(a),fill='black')
  for a in range(20,120,20):dr.text((x,y+a),str(a),fill='white')
 s.save(d/'seed.jpg')
