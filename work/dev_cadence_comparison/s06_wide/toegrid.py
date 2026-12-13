exec(open('zoom.py').read().split('for group')[0])
for group,tab in pd.read_csv('key.csv').groupby(lambda x:x//2):
 s=Image.new('RGB',(4*280,6*96),'white')
 for j,r in enumerate(tab.itertuples()):
  cap.set(cv2.CAP_PROP_POS_FRAMES,r.start+1)
  for k in range(12):
   ok,b=cap.read();img=cv2.resize(b[540:930,380:1220],(280,80));x=k%4*280;y=(j*3+k//4)*96;s.paste(Image.fromarray(img[:,:,::-1]),(x,y))
   dr=ImageDraw.Draw(s);dr.text((x,y),f'{r.clip}{k+2}',fill='yellow')
   for p in range(0,280,20):dr.line((x+p,y+75,x+p,y+80),fill='orange');dr.text((x+p,y+81),str(p),fill='black')
 s.save(f't{group}.jpg',quality=95)
