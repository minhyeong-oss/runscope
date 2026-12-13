from pathlib import Path
import cv2,numpy as np,pandas as pd
from scipy.signal import find_peaks
from PIL import Image,ImageDraw
dest=Path(__file__).resolve().parent;out=dest.parent
cap=cv2.VideoCapture(str(out.parents[1]/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
cap.set(cv2.CAP_PROP_POS_FRAMES,330);ims=[]
for n in range(331,727):
    ok,b=cap.read(); assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==n
    ims.append(b[540:900,300:1550].copy())
cap.release()
small=[cv2.resize(cv2.cvtColor(v,cv2.COLOR_BGR2GRAY),None,fx=.4,fy=.4) for v in [m[:,320:1130] for m in ims]]
# Match the lower legs and both shoes at the previously inspected approach (F350).
tpl=small[350-331][8:134,50:236]
corr=[];xy=[]
for im in small:
    _,s,_,pt=cv2.minMaxLoc(cv2.matchTemplate(im,tpl,cv2.TM_CCOEFF_NORMED));corr.append(s);xy.append(pt)
pk=find_peaks(corr,distance=16,prominence=.05)[0]
print([(n+331,round(corr[n],2)) for n in pk])
def sheets():
    for start in range(0,len(pk),5):
        sheet=Image.new('RGB',(5*265,(((min(5,len(pk)-start))*128))),'white')
        for row,n in enumerate(pk[start:start+5]):
            for col,h in enumerate(range(n,n+5)):
                if h>=len(ims):continue
                # crop common belt and both shoe silhouettes. At 1/2 scale pixel indices are used for labelling.
                x0=int((xy[n][0]-50)/.4)+705
                roi=ims[h][135:351,x0-300:x0-300+510]
                im=Image.fromarray(cv2.cvtColor(cv2.resize(roi,(255,108)),cv2.COLOR_BGR2RGB))
                sheet.paste(im,(col*265,row*128+18));d=ImageDraw.Draw(sheet);d.text((col*265,row*128),f'F{h+331}   x0={x0}',fill='black')
        sheet.save(dest/f'view{start}.jpg')
if __name__=='__main__':sheets()
