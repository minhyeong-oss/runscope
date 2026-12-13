from pathlib import Path
import sys,subprocess
import numpy as np,pandas as pd,cv2
from PIL import Image,ImageDraw
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'s06_sole_track'))
from ref import frame
t=pd.read_csv(d.parent/'s06_sole_track/trajectory.csv')
old=pd.read_csv(d.parent/'s06_sole_auto/gap.csv')
calls=pd.read_csv(d.parent/'s06_sole_track/locked.csv').set_index('clip')
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
mpl.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(4,2,figsize=(10,9),layout='constrained',width_ratios=[1,1.1])
sheet=Image.new('RGB',(4*235,4*162),'white')
vid=cv2.VideoWriter(str(d/'shoe.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),4,(740,270));assert vid.isOpened()
for i,(c,name,first) in enumerate([('I',392,393),('C',562,564),('B',587,590),('D',487,490)]):
 a=t[t['clip']==c];o=old[old['clip']==c].dropna();m,b=np.polyfit(o.x,o.belt,1)
 ok=a.accepted & a.gap.le(3); pair=a.loc[ok & ok.shift(-1,fill_value=False),'frame'].min()
 assert np.allclose(pair,calls.loc[c,'new'],equal_nan=True)
 for r in a.itertuples():
  belt=lambda x:round(m*x+b)
  assert abs(belt(r.x)-r.y-r.gap)<.501
  raw=frame(r.frame); ov=raw.copy();xx,yy=r.x,r.y
  cv2.line(ov,(xx-230,belt(xx-230)),(xx+140,belt(xx+140)),(255,180,35),1)
  cv2.circle(ov,(xx,yy),5,(0,215,255),1)
  def crop(im):return Image.fromarray(im[680:917,xx-230:xx+140,::-1])
  panel=Image.new('RGB',(740,270),'white');panel.paste(crop(raw),(0,26));panel.paste(crop(ov),(370,26));ImageDraw.Draw(panel).text((4,4),f'Stride F{name} | Frame {r.frame} | Gap {r.gap:.2f} px     Original (left) / tracked heel and belt (right)',fill='black');vid.write(cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR))
  if first<=r.frame<first+4:
   x=(r.frame-first)*235;y=i*162
   for j,im in enumerate((raw,ov)):
    cut=Image.fromarray(im[815:902,xx-155:xx+90,::-1]).resize((235,70))
    sheet.paste(cut,(x,y+19+j*70))
   ImageDraw.Draw(sheet).text((x+3,y+2),f'Stride {name} | F{r.frame} | {r.gap:.2f}px',fill='black')
 for j,ax in enumerate(axs[i]):
  ax.plot(a.frame,a.gap,color='#35567e',marker='o',ms=4);ax.axhspan(-1,3,color='#d9efdf');ax.axhline(3,color='#438259',ls='--');ax.scatter(a.frame[ok],a.gap[ok],color='#097039',zorder=3)
  ax.set_xticks(a.frame);ax.tick_params(labelsize=8)
  ax.set_ylim((-1,max(a.gap)+10) if j==0 else (-1,13))
  ax.set_title(f'F{name}  ·  '+('전체 간격' if j==0 else '접촉 기준 부근 확대'),fontsize=11)
  if j:
   for r in a[a.gap<12].itertuples():ax.annotate(f'{r.gap:.2f}',(r.frame,r.gap),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
vid.release()
test=cv2.VideoCapture(str(d/"shoe.mp4"));assert round(test.get(7))==33 and test.read()[0];test.release()
sheet.save(d/'frames.png');fig.supxlabel('원본 영상 프레임');fig.supylabel('뒤축 추적점과 추정 벨트선 사이 간격 (px)');fig.savefig(d/'gaps.png',dpi=150)
