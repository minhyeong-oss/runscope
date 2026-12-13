from ref import *
t=pd.read_csv(d/'trajectory.csv')
s=Image.new('RGB',(8*125,10*77),'white')
for i,(c,part) in enumerate(t.groupby('clip')):
 for j,r in enumerate(part.iloc[:8].itertuples()):
  x,y=r.x,r.y;b=frame(r.frame)
  cv2.circle(b,(x,y),5,(0,210,255) if r.accepted else (100,100,190),2)
  pic=b[y-95:y+25,x-154:x+96];s.paste(Image.fromarray(cv2.resize(pic,(125,60))[:,:,::-1]),(j*125,i*77))
  ImageDraw.Draw(s).text((j*125,i*77+60),f'{c} F{r.frame} {r.corr:.2f}',fill='black')
s.save(d/'check.jpg',quality=95)
