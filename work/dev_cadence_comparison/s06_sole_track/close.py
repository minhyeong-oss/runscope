from ref import *
s=Image.new('RGB',(4*265,3*135),'white')
for i,n in enumerate(range(341,353)):
 im=frame(n)[760:900,475:1005];im=cv2.resize(im,(265,105));x=i%4*265;y=i//4*135;s.paste(Image.fromarray(im[:,:,::-1]),(x,y));dr=ImageDraw.Draw(s);dr.text((x,y),str(n),fill='yellow')
 for a in range(0,265,20):dr.line((x+a,y+101,x+a,y+108),fill='orange');dr.text((x+a,y+109),str(a),fill='black')
 for a in range(0,101,10):dr.line((x,y+a,x+6,y+a),fill='orange');dr.text((x+7,y+a-5),str(a),fill='white')
s.save(d/'detail.jpg')
