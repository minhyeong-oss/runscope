from extract import *
for n0 in [461,486,608,657,681,706]:
 s=Image.new('RGB',(4*330,172),'white');d=ImageDraw.Draw(s)
 for k in range(4):
  r=ims[n0-331+k][50:350,300:960];s.paste(Image.fromarray(cv2.cvtColor(cv2.resize(r,(330,150)),cv2.COLOR_BGR2RGB)),(k*330,0))
  for p in range(0,330,20):
   d.line((k*330+p,145,k*330+p,150),fill='yellow');d.text((k*330+p,150),str(p),fill='black')
 s.save(dest/f"w{n0}.jpg")
