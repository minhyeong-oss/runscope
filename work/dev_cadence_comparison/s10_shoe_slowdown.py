from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image,ImageDraw
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
dest=out/'s10_shoe_slowdown';dest.mkdir(exist_ok=True)
marks=pd.read_csv(out/'s10_shoeflow/shoe_marks.csv',index_col=0)
frames=marks.index.to_numpy()
assert np.array_equal(frames,[350,351,352,353])
pose=pd.read_csv(br.POSE_ROOT/'Subj10_run99_side_10s_to_22s_mediapipe.csv')
times=pose.set_index(pose.source_frame_index+1).loc[frames,'source_time_s'].to_numpy()
dt=np.diff(times);assert np.allclose(dt,1/33)
displacement=-np.diff(marks[['heel_x','toe_x']].to_numpy(),axis=0)
velocity=displacement/dt[:,None]
tab=pd.DataFrame({'from':frames[:-1],'to':frames[1:],'heel_px_s':velocity[:,0],'toe_px_s':velocity[:,1]})
tab.to_csv(dest/'interval_speeds.csv',index=False)
# First observed decrease; start of slower interval and first observable endpoint.
calls=[]
for j,name in enumerate(['heel','toe']):
    k=np.flatnonzero(np.diff(velocity[:,j])<0)[0]+1
    calls.append([name,frames[k],frames[k+1]])
calls=pd.DataFrame(calls,columns=['point','interval_start','observable_frame']);calls.to_csv(dest/'video_calls.csv',index=False)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig=plt.figure(figsize=(12,5.8));gs=fig.add_gridspec(2,4,height_ratios=[1,2],left=.08,right=.98,top=.89,bottom=.13,wspace=0,hspace=.25)
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'));cap.set(cv2.CAP_PROP_POS_FRAMES,349)
gif=[]
for j,n in enumerate(frames):
    ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==n
    rgb=cv2.cvtColor(img[692:890,725:1230],cv2.COLOR_BGR2RGB)
    ax=fig.add_subplot(gs[0,j]);ax.imshow(rgb);ax.axis('off');ax.set_title(f'F{n}')
    canvas=Image.new('RGB',(505,225),'#192434');canvas.paste(Image.fromarray(rgb),(0,27));ImageDraw.Draw(canvas).text((10,6),f'F{n}   run99 | original pixels', fill='white');gif.append(canvas)
cap.release();gif[0].save(dest/'sole.gif',save_all=True,append_images=gif[1:],duration=550,loop=0)
ax=fig.add_subplot(gs[1,:])
for j,(label,color) in enumerate([('뒤축','#137a84'),('앞코','#b65028')]):
    ax.plot(frames[:-1]+.5,velocity[:,j],'.--',color=color,alpha=.55)
    for k,val in enumerate(velocity[:,j]):
        ax.hlines(val,frames[k]+.05,frames[k+1]-.05,color=color,lw=3,label=label if k==0 else None)
        ax.annotate(f'{val:.0f}',(frames[k]+.5,val),xytext=(0,7 if j==0 else -14),textcoords='offset points',ha='center',color=color)
for n in frames:ax.axvline(n,ls=':',color='gray',alpha=.5)
ax.set(xlim=(349.5,353.5),ylim=(0,2400),xticks=frames,xlabel='영상 프레임 · 가로선 하나는 두 프레임 사이의 평균 속도',ylabel='화면 왼쪽 방향 속도 (px/s)')
ax.legend();fig.suptitle('10번 run99 오른발 · 밑창 원본과 수평 속도');fig.savefig(dest/'timeline.png',dpi=155)
events=pd.read_csv(out/'multi_open_event_scores.csv').query("subject=='Subj10' and run==99 and side=='right'").video_clock_s.to_numpy()
gt=events[np.argmin(abs(events-times.mean()))]
print(tab.round(1).to_string(index=False),calls.to_string(index=False),np.round((times-gt)*1000,2))
