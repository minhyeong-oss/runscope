from extract import *
for n0 in [461,486,608,657,681,706]:
 s=Image.new('RGB',(4*310,310),'white');d=ImageDraw.Draw(s)
 for k in range(4):
  r=ims[n0-331+k][50:350,450:760];s.paste(Image.fromarray(cv2.cvtColor(r,cv2.COLOR_BGR2RGB)),(k*310,0))
  for p in range(0,310,30):
   d.line((k*310+p,285,k*310+p,300),fill='yellow');d.text((k*310+p,300),str(p),fill='black')
 s.save(dest/f'd{n0}.jpg')
