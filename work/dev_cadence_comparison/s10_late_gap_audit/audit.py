from pathlib import Path
import cv2,pandas as pd,numpy as np
from PIL import Image,ImageDraw
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
d=Path(__file__).resolve().parent;src=d.parent/'s10_gap_transfer'
cap=cv2.VideoCapture(str(d.parents[2]/'data/twente_rgb/side_running/Videos_anonymized/Subj10/run_99_side_anonymized.avi'))
traj=pd.read_csv(src/'trajectory.csv');anchors=pd.read_csv(src/'gap.csv')
summary=Image.new('RGB',(4*256,3*160),'white')
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,axs=plt.subplots(3,1,figsize=(9,8),layout='constrained')
for i,c in enumerate((475,641,684)):
 t=traj[traj['clip']==c];a=anchors[anchors['clip']==c].dropna(subset=['x','belt']);m,b=np.polyfit(a.x,a.belt,1)
 sheet=Image.new('RGB',(4*256,2*160),'white');detail=Image.new('RGB',(4*250,2*160),'white')
 for j,r in enumerate(t.itertuples()):
  cap.set(1,r.frame-1);ok,im=cap.read();assert ok and round(cap.get(1))==r.frame and r.accepted
  x,y=r.x,r.y;assert abs(m*x+b-y-r.gap)<1e-6
  ov=im.copy()
  cv2.line(ov,(x-220,round(m*(x-220)+b)),(x+100,round(m*(x+100)+b)),(250,175,0),1)
  cv2.circle(ov,(x,y),4,(0,235,255),1)
  tile=Image.new('RGB',(256,160),'white');ImageDraw.Draw(tile).text((2,1),f'F{r.frame}   {r.gap:.2f} px',fill='black')
  for k,img in enumerate([im,ov]):
   pic=img[775:867,x-182:x+74];tile.paste(Image.fromarray(pic[:,:,::-1]).resize((256,70)),(0,18+71*k))
  sheet.paste(tile,(j%4*256,j//4*160))
  if j in [0,2,4,6]:summary.paste(tile,(j//2*256,i*160))
  # Magnified original: x at 125, y of template landmark at 66, ordinate increasing 3 pixels per original pixel.
  z=Image.fromarray(im[y-16:y+29,x-40:x+40,::-1]).resize((240,135),Image.Resampling.NEAREST)
  zz=Image.new('RGB',(250,160),'white');zz.paste(z,(5,18));dr=ImageDraw.Draw(zz)
  dr.text((1,1),f'F{r.frame}',fill='black');dr.line((126,18,126,29),fill='cyan')
  for v in range(-10,26,5):
   h=67+v*3;dr.text((6,h-6),str(v),fill='yellow');dr.line((27,h,37,h),fill='yellow')
  detail.paste(zz,(j%4*250,j//4*160))
 sheet.save(d/f'F{c}.png');detail.save(d/f'detail{c}.png')
 ax=axs[i];ax.axhspan(0,5,color='#d8efdf');ax.axhline(5,color='#409278',ls='--')
 ax.plot(t.frame,t.gap,'o-',color='#384e65');hit=t.gap.le(5);pair=t.loc[hit & hit.shift(-1,fill_value=False),'frame'].min();ax.axvline(pair,color='#c76a19',ls=':')
 for r in t.itertuples():ax.annotate(f'{r.gap:.2f}',(r.frame,r.gap),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
 ax.set(xticks=t.frame,ylim=(0,50),ylabel='px',title=f'F{c}   |   자동 후보 F{int(pair)}')
summary.save(d/'cases.png');fig.supxlabel('영상 프레임');fig.savefig(d/'gaps.png',dpi=160)
