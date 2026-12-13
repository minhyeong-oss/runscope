from pathlib import Path
import sys,cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw
dest=Path(__file__).resolve().parent;out=dest.parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
pose=pd.read_csv(br.POSE_ROOT/'Subj06_run99_side_10s_to_22s_mediapipe.csv')
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj06/run_99_side_anonymized.avi'))
cap.set(cv2.CAP_PROP_POS_FRAMES,330)
sheet=Image.new('RGB',(7*214,4*145),'white');d=ImageDraw.Draw(sheet)
for i in range(28):
 ok,b=cap.read();h,w=b.shape[:2];pt=pose.iloc[i];pts=np.array([[pt[s+'_foot_index_x']*w,pt[s+'_foot_index_y']*h] for s in ['right','left']])
 for xy,col in zip(pts,[(225,255,0),(0,155,255)]):cv2.circle(b,xy.round().astype(int),8,col,2)
 im=Image.fromarray(cv2.cvtColor(b[450:920,430:1490],cv2.COLOR_BGR2RGB)).resize((214,112));x=i%7*214;y=i//7*145
 sheet.paste(im,(x,y+20));d.text((x,y),str(i+331),fill='black')
sheet.save(dest/'preview.jpg')
