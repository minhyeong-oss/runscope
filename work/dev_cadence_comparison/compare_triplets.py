from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

out=Path(__file__).resolve().parent
root=out.parents[1]
d=pd.read_csv(out/'prescore.csv')
steps=range(-5,6)
frames={i:Image.new('RGB',(1116,596),'#15212c') for i in steps}
events=[]
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',19)
for row,n in enumerate([338,372]):
    cur=d[d.source_row==n].iloc[0]
    subject,run,side=cur[['subject','run','side']]
    assert (subject,run) in [('Subj09',99),('Subj10',99)]
    group=d[(d.subject==subject)&(d.run==run)&(d.side==side)].sort_values('H').reset_index(drop=True)
    pos=group.index[group.source_row==n][0]
    triplet=group.iloc[pos-1:pos+2]
    pose=pd.read_csv(root/f'experiments/boundary_regression_v1/artifacts/raw_pose/{subject}_run99_side_10s_to_22s_mediapipe.csv')
    cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/{subject}/run_99_side_anonymized.avi'))
    for col,r in enumerate(triplet.itertuples()):
        events.append(dict(target=n,source_row=r.source_row,H=r.H,rhythm=r.rhythm))
        anchor=np.argmin(abs(pose.source_time_s-r.H))
        times=pose.iloc[anchor-5:anchor+6]
        assert len(times)==11 and np.all(np.diff(times.source_frame_index)==1)
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(times.iloc[0].source_frame_index))
        tiles=[];points=[]
        for p in times.itertuples():
            ok,b=cap.read()
            assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1==p.source_frame_index
            h,w=b.shape[:2]
            for leg in (('right' if side=='left' else 'left'),side):
                xy=np.array([[getattr(p,f'{leg}_{j}_x')*w,getattr(p,f'{leg}_{j}_y')*h] for j in ['hip','knee','ankle','heel','foot_index']]).round()
                valid=np.isfinite(xy).all(axis=1);points.extend(xy[valid]);color=(80,175,255) if leg!=side else (240,240,0)
                for a,z in [(0,1),(1,2),(2,3),(3,4),(4,2)]:
                    if valid[a] and valid[z]:cv2.line(b,tuple(xy[a].astype(int)),tuple(xy[z].astype(int)),color,2,cv2.LINE_AA)
            tiles.append(b)
        lo=np.maximum(np.min(points,axis=0).astype(int)-24,0);hi=np.minimum(np.max(points,axis=0).astype(int)+24,[w,h])
        for k,b,p in zip(steps,tiles,times.itertuples()):
            im=Image.fromarray(cv2.cvtColor(b[lo[1]:hi[1],lo[0]:hi[0]],cv2.COLOR_BGR2RGB))
            im.thumbnail((366,226));canvas=frames[k];x=372*col;y=298*row
            canvas.paste(im,(x+(372-im.width)//2,y+36))
            pen=ImageDraw.Draw(canvas)
            role=['Previous','Current','Next'][col]
            pen.text((x+8,y+5),f'{subject} {side}  |  {role} #{r.source_row}',font=font,fill='white')
            note=f'F{p.source_frame_index+1}    H {(p.source_time_s-r.H)*1000:+.0f} ms'
            if col==1 and p.Index==np.argmin(abs(pose.source_time_s-r.rhythm)):note+='   * rhythm'
            pen.text((x+8,y+266),note,font=font,fill='#8cf4ed')
    cap.release()
frames[0].save(out/'triplets338_372.png')
frames[-5].save(out/'triplets338_372.gif',save_all=True,append_images=[frames[i] for i in list(steps)[1:]],duration=220,loop=0)
# Apply archived force-reference errors only after rendering.
df=pd.DataFrame(events).merge(pd.read_csv(root/'work/dev_shift_direction/swap_fallback/scored.csv',usecols=['source_row','Herr']),on='source_row',validate='one_to_one')
df['force_time']=df.H-df.Herr/1000
df.to_csv(out/'triplets338_372_score.csv',index=False)
for n,g in df.groupby('target'):
    print(n,g[['source_row','Herr']].round(2).to_numpy(),'intervals H/force',np.diff(g.H)*1000,np.diff(g.force_time)*1000,'current corrected err',g.iloc[1].Herr+1000*(g.iloc[1].rhythm-g.iloc[1].H))
