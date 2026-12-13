from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
out=Path(__file__).resolve().parent
root=out.parents[1]
pairs=pd.read_csv(out/'s05_run99_rise_prescore.csv',usecols=['old','early']).sample(frac=1,random_state=157)
pose=pd.read_csv(root/'experiments/boundary_regression_v1/artifacts/raw_pose/Subj05_run99_side_10s_to_22s_mediapipe.csv').set_index('source_frame_index')
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj05/run_99_side_anonymized.avi'))
w,h=[int(cap.get(i)) for i in [3,4]]
key=[]
for page in range(3):
    group=pairs.iloc[page*4:page*4+4]
    board=Image.new('RGB',(5*250,len(group)*178),'#fafafa')
    draw=ImageDraw.Draw(board)
    for row,r in enumerate(group.itertuples()):
        code=chr(65+page*4+row)
        a,b=[round(v*33) for v in [r.early,r.old]]
        key.append((code,a+1,b+1))
        frames=np.arange(a-1,b+2)
        points=np.array([pose.loc[frames,[f'{side}_{j}_{axis}' for j in ['ankle','heel','foot_index'] for axis in 'xy']].to_numpy().reshape(-1,3,2)*[w,h] for side in ['right','left']])
        # Fixed crop, wide enough for the actual advancing shoe even during a tracking slip.
        cx=int(np.median(points[0,:,:,0]));cy=int(np.median(points[0,:,:,1]))
        x=max(0,min(cx-160,w-320));y=max(0,min(cy-85,h-170))
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]))
        for col,f in enumerate(frames):
            ok,raw=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==f+1
            patch=raw[y:y+170,x:x+320]
            over=patch.copy()
            for leg,color in [(1,(20,155,255)),(0,(255,255,0))]:
                xy=np.rint(points[leg,col]-[x,y]).astype(np.int32)
                cv2.polylines(over,[xy],True,color,2,cv2.LINE_AA)
            for i,img in enumerate([patch,over]):
                tile=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).resize((184,81))
                board.paste(tile,(250*col,178*row+15+i*81))
            draw.text((250*col+2,178*row),f"{code}   {f-a:+d}   "+('EARLY' if f==a else 'OLD' if f==b else ''),fill='black')
    board.save(out/f's05_shoe_review_{page+1}.jpg',quality=95)
pd.DataFrame(key,columns=['code','early','old']).to_csv(out/'s05_shoe_review_key.csv',index=False)
cap.release()
