from extract import *
for i in range(0,len(pk),4):
 s=Image.new('RGB',(4*325,4*144),'white');d=ImageDraw.Draw(s)
 for j,n in enumerate(pk[i:i+4]):
  for k in range(4):
   im=Image.fromarray(cv2.cvtColor(cv2.resize(ims[n+k][60:432,180:1140],(320,124)),cv2.COLOR_BGR2RGB));x=k*325;y=j*144;s.paste(im,(x,y));d.text((x,y),str(n+331+k),fill='yellow')
   for p in range(0,320,20):
    d.line((x+p,y+118,x+p,y+125),fill='red');d.text((x+p,y+125),str(p),fill='black')
 s.save(dest/f'grid{i}.jpg',quality=94)
