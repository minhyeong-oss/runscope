from pathlib import Path
import json,html
import pandas as pd,numpy as np
from PIL import Image,ImageDraw,ImageFont
o=Path(__file__).resolve().parent; study=o.parent
src=study/'independent_blind_subset_v1';out=o/'toe_photos';out.mkdir(exist_ok=True)
exp=next(p/'experiments' for p in o.parents if (p/'experiments/phase_domain_audit_v1').exists())
pred=pd.read_csv(exp/'phase_domain_audit_v1/personal_events.csv').query("mode=='legacy' and kph==8.1")
reviews=pd.read_csv(o/'review.csv').query("event=='toe_off'")
clips=json.loads((src/'manifest.js').read_text()[14:-1]);orig=json.loads((study/'assisted_30s/manifest.js').read_text()[14:-1])
font=lambda n:ImageFont.truetype('/System/Library/Fonts/AppleSDGothicNeo.ttc',n)
rows=[];sans=font(20)
for m,c in zip(json.loads((src/'frame_map.json').read_text()),clips):
 cid=c['id'];assert cid==m['id']
 ts=np.array(c['pts'])*c['num']/c['den'];oc=next(k for k in orig if k['id']==m['clip'])
 assert list(c['pts'])==oc['pts'][m['first_original']-1:m['last_original']]
 pp=np.load(study/'training_pose_30hz_v1'/(m['clip']+'.npz'));pt=pp['t'];pose=pp['pose']
 for side in ['left','right']:
  rs=reviews[(reviews['clip']==cid)&(reviews.side==side)].copy()
  marks=rs[['rater01','rater02','rater03','rater04']].to_numpy(int)
  mids=np.median(marks,axis=1);ordered=pred[(pred['clip']==m['clip'])&(pred.side==side)].sort_values('IC')
  for pos,(_,r) in enumerate(ordered.iterrows()):
   if not ts[0]<=r.Mix<=ts[-1]:continue
   f=1+np.argmin(abs(ts-r.Mix)); k=np.argmin(abs(mids-f));refs=marks[k];fs=[f,*refs]
   # same stride: every annotation falls between this frozen IC and the next same-side IC
   assert pos+1<len(ordered) and all(r.IC<ts[x-1]<ordered.iloc[pos+1].IC for x in fs)
   assert all(abs(f-n)>3 for n in refs)
   ids=[11,23,25,27,29,31] if side=='left' else [12,24,26,28,30,32]
   imgs=[];points=[]
   for ff in fs:
    path=src/'frames'/cid/f'{ff:05}.jpg';im=Image.open(path).convert('RGB')
    assert path.resolve().name==f"{ff+m['first_original']-1:05}.jpg"
    j=np.argmin(abs(pt-ts[ff-1]));p=pose[j,ids];xy=p[:,:2]*im.size
    imgs.append(im);points.append((xy,p[:,2]))
   # Same crop for all five images; preserve the raw belt pixels in the lower strip.
   feet=np.concatenate([xy[-3:] for xy,_ in points]);w,h=imgs[0].size
   tile=244;cx,cy=(feet.min(0)+feet.max(0))/2
   cw=int(max(0.42*w,np.ptp(feet[:,0])+0.17*w,(np.ptp(feet[:,1])+0.11*h)*1.70));cw=min(w,cw)
   ch=int(cw/1.7);x=int(np.clip(cx-cw/2,0,w-cw));y=int(np.clip(cy-ch/2+ch*.09,0,h-ch))
   canvas=Image.new('RGB',(5*tile+24,630),'#f2f5f5');draw=ImageDraw.Draw(canvas)
   leg='왼발' if side=='left' else '오른발'
   draw.text((12,8),f'{cid}   {leg} 이지   ·   같은 보폭에서 고른 다섯 장면',font=font(26),fill='#16353a')
   for i,(im,(xy,vis),ff) in enumerate(zip(imgs,points,fs)):
    X=12+i*tile
    draw.text((X,48),f'{"혼합 모델" if i==0 else "판독자 0"+str(i)}   F{ff}',font=sans,fill='#16353a')
    raw=im.crop((x,y,x+cw,y+ch)).resize((tile-4,140))
    im=im.copy();d=ImageDraw.Draw(im)
    for j in range(5):
     if min(vis[j:j+2])>=.5 and np.isfinite(xy[j:j+2]).all():d.line([tuple(xy[j]),tuple(xy[j+1])],fill='#00ccff',width=max(2,w//120))
    im.thumbnail((tile-4,335));canvas.paste(im,(X+(tile-im.width)//2,78));canvas.paste(raw,(X,428))
    draw.text((X,578),f'원본 F{ff+m["first_original"]-1}'+(f'   (+{ff-f}f)' if i else ''),font=font(17),fill='#244448')
   draw.text((12,606),'위: 해당 발 쪽 포즈 추정선    아래: 같은 위치를 확대한 원본 사진    F: 블라인드 구간 프레임',font=font(16),fill='#385056')
   file=f'{cid}_{side}_{k+1}.jpg';canvas.save(out/file,quality=89)
   rows.append([cid,side,k+1,f,*refs,1+np.argmin(abs(ts-r.Ridge)),1+np.argmin(abs(ts-r.TCN)),file])
df=pd.DataFrame(rows,columns=['clip','side','stride','model',*[f'rater0{i}' for i in range(1,5)],'ridge','tcn','file'])
assert len(df)==24 and not df.duplicated(['clip','side','stride']).any()
df.to_csv(out/'frames.csv',index=False)
s='<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>이지 프레임 비교</title><style>body{max-width:1240px;margin:20px auto;font:16px system-ui}img{width:100%}</style><h1>같은 보폭의 이지 프레임 비교</h1><p>모델과 네 판독자가 고른 이지 사건이 모델의 같은 발 착지와 다음 착지 사이에 함께 들어간 24개 보폭입니다. 관절선은 가장 가까운 약 30 Hz 저장 포즈이며, 확대 사진에는 표시를 덧그리지 않았습니다. 번호는 구간 기준입니다.</p>'
for r in df.itertuples():s+=f'<h3>{r.clip} · {r.side} · {r.stride}번째</h3><a href="{r.file}"><img loading="lazy" src="{r.file}"></a>'
(out/'index.html').write_text(s+'</html>')
print(df.to_string(index=False));print((df.iloc[:,4:8].values-df.model.to_numpy()[:,None]).min(0),(df.iloc[:,4:8].values-df.model.to_numpy()[:,None]).max(0))
