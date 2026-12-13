from pathlib import Path
import numpy as np,pandas as pd,cv2
from PIL import Image,ImageDraw
out=Path(__file__).resolve().parent;root=out.parents[1]
d=pd.read_csv(out/'prescore.csv').set_index('source_row')
rng=np.random.default_rng(559)
ids=rng.permutation([15,18,19,40,49,69,81])
frames=[];mapping=[]
for j,n in enumerate(ids):
 r=d.loc[n];assert r.subject=='Subj05' and r.side=='right'
 z=pd.read_csv(root/f'experiments/boundary_regression_v1/artifacts/raw_pose/Subj05_run{r.run}_side_10s_to_22s_mediapipe.csv')
 a=np.argmin(abs(z.source_time_s-r.H));start=a-int(rng.integers(4,7));z=z.iloc[start:start+10]
 cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/Subj05/run_{r.run}_side_anonymized.avi'))
 w,h=cap.get(3),cap.get(4)
 x=int(np.nanmedian(z.right_heel_x)*w); y=int(np.nanmax(z.right_heel_y)*h)
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(z.iloc[0].source_frame_index))
 row=Image.new('RGB',(1600,115))
 for k,v in enumerate(z.itertuples()):
    ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1==v.source_frame_index
    patch=img[max(0,y-101):min(int(h),y+44),max(0,x-126):min(int(w),x+126)]
    im=Image.fromarray(cv2.cvtColor(patch,cv2.COLOR_BGR2RGB));im.thumbnail((159,94));row.paste(im,(k*160,18))
    ImageDraw.Draw(row).text((k*160+4,2),f'{chr(65+j)}{k+1}',fill='white')
    mapping.append((chr(65+j),k+1,n,v.source_frame_index+1,v.source_time_s))
 frames.append(row);cap.release()
sheet=Image.new('RGB',(1600,115*7))
for j,row in enumerate(frames):sheet.paste(row,(0,115*j))
sheet.save(out/'s05_contact_frames.jpg',quality=95)
pd.DataFrame(mapping,columns=['clip','tile','id','frame','time']).to_csv(out/'s05_frames_key.csv',index=False)
