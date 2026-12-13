from pathlib import Path
import cv2,numpy as np,pandas as pd
from scipy.signal import find_peaks
from PIL import Image,ImageDraw
dest=Path(__file__).resolve().parent;out=dest.parent
cap=cv2.VideoCapture(str(out.parents[1]/'data/twente_rgb/side_running/Videos_anonymized/Subj06/run_99_side_anonymized.avi'))
cap.set(cv2.CAP_PROP_POS_FRAMES,330);ims=[]
for n in range(331,727):
    ok,b=cap.read(); assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==n
    ims.append(b[510:950,120:1590].copy())
cap.release()
small=[cv2.resize(cv2.cvtColor(v,cv2.COLOR_BGR2GRAY),None,fx=.4,fy=.4) for v in [m[:,150:1120] for m in ims]]
# Match the lower legs and both shoes at the previously inspected approach (F342).
# Remove static treadmill and use the saved pose at the separated frame to reject opposite-foot matches.
import sys
sys.path.insert(0,str(out.parents[1]/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
pose=pd.read_csv(br.POSE_ROOT/'Subj06_run99_side_10s_to_22s_mediapipe.csv')
bg=np.median(small[::5],axis=0).astype('uint8')
small=[cv2.absdiff(m,bg) for m in small]
tpl=small[342-331][12:154,80:274]
corr=[];xy=[]
for im in small:
    _,s,_,pt=cv2.minMaxLoc(cv2.matchTemplate(im,tpl,cv2.TM_CCOEFF_NORMED));corr.append(s);xy.append(pt)
corr=np.array(corr)
lead=(pose.left_foot_index_x-pose.right_foot_index_x).to_numpy()
allowed=np.zeros(len(lead),bool)
for j in range(len(lead)-3):allowed[j]=np.nanmedian(lead[j+1:j+4])>0
pk=find_peaks(np.where(allowed,corr,-1),distance=16,prominence=.05)[0]
pk=pk[pk+3<len(ims)]
print([(n+331,round(corr[n],2)) for n in pk])
def sheets():
    for start in range(0,len(pk),5):
        sheet=Image.new('RGB',(5*265,(((min(5,len(pk)-start))*128))),'white')
        for row,n in enumerate(pk[start:start+5]):
            for col,h in enumerate(range(n,n+5)):
                if h>=len(ims):continue
                # crop common belt and both shoe silhouettes. At 1/2 scale pixel indices are used for labelling.
                x0=int((xy[n][0]-80)/.4)+399
                roi=ims[h][205:421,x0-120:x0-120+510]
                im=Image.fromarray(cv2.cvtColor(cv2.resize(roi,(255,108)),cv2.COLOR_BGR2RGB))
                sheet.paste(im,(col*265,row*128+18));d=ImageDraw.Draw(sheet);d.text((col*265,row*128),f'F{h+331}   x0={x0}',fill='black')
        sheet.save(dest/f'view{start}.jpg')
if __name__=='__main__':sheets()
