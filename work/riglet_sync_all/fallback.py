from extract import extract,out,tmp
from read_video import read
import json
from PIL import Image,ImageDraw
items=[('AJ026',1,4),('PC008',1,3),('SM019',2,3),('DA013',2,4),('RC023',2,5)]
sh=Image.new('RGB',(805,len(items)*64),'white');d=ImageDraw.Draw(sh);extra=[]
for i,(s,n,tr) in enumerate(items):
 batch=extract(s,n,tr);r=read(batch)[0];extra.append({**batch['chosen'][0],**r});name=f'{s}_{n}_{tr}';sh.paste(Image.open(tmp/(name+'.jpg')),(76,64*i));d.text((0,64*i+18),name,fill='black')
sh.save(tmp/'fallback.jpg');(out/'fallback_reads.json').write_text(json.dumps(extra,indent=2))
