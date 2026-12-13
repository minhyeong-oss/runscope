from pathlib import Path
import sys,cv2,pandas as pd,numpy as np
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
old=here.parent/'s06_sole_auto'
scope={'__file__':str(old/'detect.py')}
exec((old/'detect.py').read_text().split('rows=[]')[0],scope)
g=pd.read_csv(old/'gap.csv'); locked=pd.read_csv(here.parent/'s06_wide/locked.csv').set_index('clip')
video=scope['cap'];points={}
def trace(f,event,arg):
 if f.f_code is scope['contour'].__code__ and event=='return':
  loc=f.f_locals;points['xy']=(loc.get('x',np.array([],int)),loc.get('y',np.array([],int)))
 return trace
summary=Image.new('RGB',(3*345,4*115),'white')
for j,(c,base,selected) in enumerate([('G',367,[368,369,370]),('C',562,[565,566,567]),('D',487,[491,492,493]),('E',636,[637,638,639])]):
 t=g[g['clip']==c];v=t.dropna();slope,inter=np.polyfit(v.x,v.belt,1)
 sheet=Image.new('RGB',(3*345,((len(t)+2)//3)*115),'white')
 print(c,'belt y@x620',round(620*slope+inter,2));print(t[['frame','x','y','gap']].round(1).to_string(index=False))
 for i,r in enumerate(t.itertuples()):
  video.set(1,r.frame-1);ok,b=video.read();assert ok
  sys.settrace(trace);x,y=scope['contour'](r.frame);sys.settrace(None)
  assert np.allclose([x,y],[r.x,r.y],equal_nan=True)
  xx,yy=points['xy'];b[yy+650,xx+250]=[40,210,230]
  l=395;rt=985
  cv2.line(b,(l,round(l*slope+inter)),(rt,round(rt*slope+inter)),(255,170,30),2)
  if np.isfinite(x):cv2.circle(b,(round(x),round(y)),6,(0,0,255),2)
  im=Image.fromarray(cv2.resize(b[725:900,l:rt],(345,97))[:,:,::-1]);panel=Image.new('RGB',(345,115),'white');panel.paste(im,(0,18))
  ImageDraw.Draw(panel).text((2,2),f'F{r.frame}   gap {r.gap:+.1f} px' if np.isfinite(y) else f'F{r.frame}   no edge',fill='black')
  sheet.paste(panel,(i%3*345,i//3*115))
  if r.frame in selected:summary.paste(panel,(selected.index(r.frame)*345,j*115))
 sheet.save(here/f'F{base}.png')
summary.save(here/'examples.png')
